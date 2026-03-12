"""
DRAEM-style synthetic anomaly generation for domain adaptation training.

Uses Perlin noise masks + DTD texture dataset to synthesise pixel-level
anomalies on normal training images.  Adapted for greyscale X-ray domain:
DTD textures are converted to grey and blended with a darkening bias (typical
for X-ray weld defects where material absence → darker region).
"""
import os
import cv2
import math
import random
import numpy as np
import torch
import imgaug.augmenters as iaa
from glob import glob
from perlin import rand_perlin_2d_np


class SyntheticAnomalyGenerator:
    """Generate synthetic anomaly images and corresponding GT masks.

    Parameters
    ----------
    dtd_dir : str
        Path to the Describable Textures Dataset directory (e.g. ``datasets/dtd/images``).
    image_size : int
        Target spatial size (H=W).
    config : OmegaConf
        Full config object.  Uses ``config.model.synthetic_anomaly.*``.
    """

    def __init__(self, dtd_dir: str, image_size: int, config):
        sa_cfg = config.model.synthetic_anomaly
        self.image_size = image_size
        self.resize_shape = (image_size, image_size)
        self.transparency_range = (sa_cfg.get("transparency_min", 0.15),
                                   sa_cfg.get("transparency_max", 0.8))
        self.to_grey = sa_cfg.get("to_grey", True)
        self.anomaly_ratio = sa_cfg.get("anomaly_ratio", 0.5)  # P(inject anomaly)

        # Collect all DTD texture source images
        self.texture_paths = sorted(
            glob(os.path.join(dtd_dir, "**", "*.jpg"), recursive=True)
            + glob(os.path.join(dtd_dir, "**", "*.png"), recursive=True)
        )
        if len(self.texture_paths) == 0:
            raise FileNotFoundError(
                f"No texture images found under {dtd_dir}. "
                "Download DTD from https://www.robots.ox.ac.uk/~vgg/data/dtd/ "
                "and extract to this path."
            )

        # imgaug random augmenter for texture images
        self.aug = iaa.Sequential([
            iaa.Sometimes(0.5, iaa.GammaContrast((0.5, 2.0))),
            iaa.Sometimes(0.5, iaa.Affine(rotate=(-45, 45))),
            iaa.Sometimes(0.5, iaa.Fliplr(1.0)),
            iaa.Sometimes(0.5, iaa.Flipud(1.0)),
        ])

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def __call__(self, image: np.ndarray):
        """Augment a single image (H, W, C) in [0, 1] float32.

        Returns
        -------
        aug_image : np.ndarray   (H, W, C) float32 [0, 1]
        mask      : np.ndarray   (H, W, 1) float32 {0, 1}
        has_anomaly : float      1.0 or 0.0
        """
        # Decide whether to inject anomaly
        if random.random() > self.anomaly_ratio:
            return (image.copy(),
                    np.zeros((*self.resize_shape, 1), dtype=np.float32),
                    0.0)

        texture_path = random.choice(self.texture_paths)
        return self._augment(image, texture_path)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------
    def _augment(self, image: np.ndarray, texture_path: str):
        H, W = self.resize_shape

        # --- Load & augment texture source ---
        texture = cv2.imread(texture_path)
        if texture is None:
            # Fallback: uniform noise if texture unreadable
            texture = np.random.randint(0, 256, (H, W, 3), dtype=np.uint8)
        texture = cv2.resize(texture, (W, H))
        texture = self.aug(image=texture)

        if self.to_grey:
            texture = cv2.cvtColor(texture, cv2.COLOR_BGR2GRAY)
            texture = np.stack([texture] * 3, axis=-1)  # expand back to 3ch

        texture = texture.astype(np.float32) / 255.0

        # --- Generate Perlin noise mask ---
        perlin_scale = 6
        min_perlin_scale = 0
        sx = 2 ** random.randint(min_perlin_scale, perlin_scale)
        sy = 2 ** random.randint(min_perlin_scale, perlin_scale)
        perlin_noise = rand_perlin_2d_np((H, W), (sx, sy))
        # Random rotation (0/90/180/270)
        perlin_noise = np.rot90(perlin_noise, k=random.randint(0, 3))

        threshold = 0.5
        mask = (perlin_noise > threshold).astype(np.float32)
        mask = mask[..., np.newaxis]  # (H, W, 1)

        # --- Blend ---
        beta = random.uniform(*self.transparency_range)
        #  result = original*(1-mask) + [(1-beta)*texture + beta*original] * mask
        aug_image = image * (1 - mask) + ((1 - beta) * texture + beta * image) * mask
        aug_image = np.clip(aug_image, 0.0, 1.0).astype(np.float32)

        if mask.sum() == 0:
            return image.copy(), mask, 0.0

        return aug_image, mask, 1.0

    def generate_batch(self, images_tensor: torch.Tensor):
        """Process a batch of images in [-1, 1] tensor format (B, C, H, W).

        Returns
        -------
        aug_images : torch.Tensor  (B, C, H, W) [-1, 1]
        masks      : torch.Tensor  (B, 1, H, W) {0, 1}
        has_anomaly: torch.Tensor  (B,) float
        """
        B = images_tensor.shape[0]
        device = images_tensor.device

        aug_list, mask_list, label_list = [], [], []
        for i in range(B):
            # Convert tensor [-1,1] → numpy [0,1] (H,W,C)
            img_np = ((images_tensor[i].cpu().permute(1, 2, 0).numpy() + 1) / 2).astype(np.float32)
            aug_np, msk_np, has = self(img_np)
            # Convert back to tensor [-1,1]
            aug_t = torch.from_numpy(aug_np).permute(2, 0, 1) * 2 - 1  # (C,H,W)
            msk_t = torch.from_numpy(msk_np).permute(2, 0, 1)          # (1,H,W)
            aug_list.append(aug_t)
            mask_list.append(msk_t)
            label_list.append(has)

        aug_images = torch.stack(aug_list, dim=0).to(device)
        masks = torch.stack(mask_list, dim=0).to(device)
        has_anomaly = torch.tensor(label_list, dtype=torch.float32, device=device)
        return aug_images, masks, has_anomaly
