import os
import torch
import torch.nn.functional as F
from torchvision.transforms import transforms


def normalize_for_feature_extractor(x):
    transform = transforms.Compose([
        transforms.Lambda(lambda t: (t + 1) / 2),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return transform(x)


def _neighbor_anisotropy_score(feature_map, scales=None):
    """
    Multi-scale 8-neighbor anisotropy score.
    scales: list of pixel distances for neighborhood, e.g. [1, 2, 4]
    """
    if scales is None:
        scales = [1]
    feat = F.normalize(feature_map, dim=1, eps=1e-6)
    all_scores = []
    for s in scales:
        feat_pad = F.pad(feat, (s, s, s, s), mode="replicate")
        # 8 neighbors: up, down, left, right, and 4 diagonals
        neighbors = [
            feat_pad[:, :, 0:-2*s, s:-s],       # up
            feat_pad[:, :, 2*s:,   s:-s],       # down
            feat_pad[:, :, s:-s,   0:-2*s],     # left
            feat_pad[:, :, s:-s,   2*s:],       # right
            feat_pad[:, :, 0:-2*s, 0:-2*s],     # up-left
            feat_pad[:, :, 0:-2*s, 2*s:],       # up-right
            feat_pad[:, :, 2*s:,   0:-2*s],     # down-left
            feat_pad[:, :, 2*s:,   2*s:],       # down-right
        ]
        sims = []
        for nb in neighbors:
            sims.append((feat * nb).sum(dim=1, keepdim=True))
        mean_sim = sum(sims) / len(sims)
        all_scores.append(1.0 - mean_sim)
    # average across scales
    return sum(all_scores) / len(all_scores)


def _quantize_score_to_masks(score_map, num_bins):
    batch_size, _, h, w = score_map.shape
    masks = torch.zeros(batch_size, num_bins, h, w, device=score_map.device)

    for b in range(batch_size):
        score_flat = score_map[b, 0].flatten()
        quantiles = torch.quantile(
            score_flat,
            torch.linspace(0, 1, num_bins + 1, device=score_map.device),
        )

        for i in range(num_bins):
            low = quantiles[i]
            high = quantiles[i + 1]
            if i == num_bins - 1:
                bin_mask = (score_map[b, 0] >= low) & (score_map[b, 0] <= high)
            else:
                bin_mask = (score_map[b, 0] >= low) & (score_map[b, 0] < high)
            masks[b, i] = bin_mask.float()

    return masks


def compute_patch_step_masks(input_tensor, feature_extractor, config):
    adaptive_cfg = config.model.adaptive_step

    step_values = [int(v) for v in adaptive_cfg.steps]
    step_values = sorted(step_values)

    low_similarity_high_step = bool(adaptive_cfg.low_similarity_high_step)
    if not low_similarity_high_step:
        step_values = step_values[::-1]

    # multi-scale neighborhood distances
    neighbor_scales = [1, 2]
    if hasattr(adaptive_cfg, 'neighbor_scales'):
        neighbor_scales = [int(s) for s in adaptive_cfg.neighbor_scales]

    # layer weights: [layer1, layer2, layer3]
    layer_weights = [0.2, 0.4, 0.4]
    if hasattr(adaptive_cfg, 'layer_weights'):
        layer_weights = [float(w) for w in adaptive_cfg.layer_weights]
    w_sum = sum(layer_weights)
    layer_weights = [w / w_sum for w in layer_weights]

    normalized_input = normalize_for_feature_extractor(input_tensor)
    features = feature_extractor(normalized_input)

    # compute anisotropy for all 3 layers
    scores = []
    for feat in features:
        s = _neighbor_anisotropy_score(feat, scales=neighbor_scales)
        scores.append(s)

    # fuse to smallest spatial size (layer3)
    target_size = features[2].shape[-2:]
    fused_score = torch.zeros(scores[2].shape, device=input_tensor.device)
    for i, (s, w) in enumerate(zip(scores, layer_weights)):
        s_resized = F.interpolate(s, size=target_size, mode="bilinear", align_corners=False)
        fused_score += w * s_resized

    smooth_kernel = int(adaptive_cfg.smooth_kernel)
    if smooth_kernel > 1:
        if smooth_kernel % 2 == 0:
            smooth_kernel += 1
        padding = smooth_kernel // 2
        fused_score = F.avg_pool2d(fused_score, smooth_kernel, stride=1, padding=padding)

    min_val = fused_score.amin(dim=(2, 3), keepdim=True)
    max_val = fused_score.amax(dim=(2, 3), keepdim=True)
    fused_score = (fused_score - min_val) / (max_val - min_val + 1e-8)

    score_map_img = F.interpolate(
        fused_score,
        size=input_tensor.shape[-2:],
        mode="bilinear",
        align_corners=False,
    )

    # soft fusion mode: return continuous score map
    use_soft = True
    if hasattr(adaptive_cfg, 'soft_fusion'):
        use_soft = bool(adaptive_cfg.soft_fusion)

    if use_soft:
        return step_values, None, score_map_img
    else:
        patch_masks = _quantize_score_to_masks(fused_score, len(step_values))
        image_masks = F.interpolate(
            patch_masks,
            size=input_tensor.shape[-2:],
            mode="nearest",
        )
        return step_values, image_masks, score_map_img


def adaptive_patch_reconstruct(input_tensor, reconstruction, feature_extractor, config, with_grad=False):
    with torch.no_grad():
        step_values, image_masks, score_map = compute_patch_step_masks(input_tensor, feature_extractor, config)

    adaptive_cfg = config.model.adaptive_step
    use_soft = True
    if hasattr(adaptive_cfg, 'soft_fusion'):
        use_soft = bool(adaptive_cfg.soft_fusion)

    if use_soft and len(step_values) == 2:
        # Soft fusion: continuous interpolation between low-step and high-step reconstruction
        step_low, step_high = step_values[0], step_values[-1]
        x0_low = reconstruction(
            input_tensor, input_tensor, config.model.w,
            start_step=step_low, with_grad=with_grad, return_all=False,
        )
        x0_high = reconstruction(
            input_tensor, input_tensor, config.model.w,
            start_step=step_high, with_grad=with_grad, return_all=False,
        )
        # score_map: 0=normal(low step), 1=anomalous(high step)
        w_map = score_map  # [B, 1, H, W]
        x0_fused = (1.0 - w_map) * x0_low + w_map * x0_high
        return x0_fused

    elif use_soft and len(step_values) > 2:
        # Multi-level soft fusion: piecewise linear interpolation
        n_levels = len(step_values)
        x0_levels = []
        for sv in step_values:
            x0_step = reconstruction(
                input_tensor, input_tensor, config.model.w,
                start_step=sv, with_grad=with_grad, return_all=False,
            )
            x0_levels.append(x0_step)

        # Map score_map [0,1] to level indices with continuous weights
        scaled = score_map * (n_levels - 1)  # [B, 1, H, W] in [0, n_levels-1]
        x0_fused = torch.zeros_like(input_tensor)
        for i in range(n_levels):
            # triangular weight: peaks at i, linear decay to i-1 and i+1
            w_i = torch.clamp(1.0 - torch.abs(scaled - i), min=0.0)
            x0_fused += w_i * x0_levels[i]
        return x0_fused

    else:
        # Hard mask fusion (original behavior)
        x0_fused = torch.zeros_like(input_tensor)
        mask_sum = torch.zeros_like(input_tensor[:, :1])
        for idx, step_value in enumerate(step_values):
            x0_step = reconstruction(
                input_tensor, input_tensor, config.model.w,
                start_step=step_value, with_grad=with_grad, return_all=False,
            )
            step_mask = image_masks[:, idx:idx + 1]
            x0_fused += x0_step * step_mask
            mask_sum += step_mask
        x0_fused = x0_fused / torch.clamp(mask_sum, min=1e-6)
        return x0_fused


if __name__ == "__main__":
    import sys
    import argparse
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pathlib import Path
    from PIL import Image
    from resnet import wide_resnet50_2

    SAVE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "anisotropy_vis")
    os.makedirs(SAVE_DIR, exist_ok=True)

    parser = argparse.ArgumentParser(description="Visualize neighbor anisotropy scores")
    parser.add_argument("--image", type=str, default='datasets/MVTec-AD/weld/test/abnormal/A_DJ-RT-20220621-6_slice_3.png', help="Path to input image (png)")
    parser.add_argument("--image_size", type=int, default=256, help="Resize to this size")
    parser.add_argument("--device", type=str, default="cuda", help="cpu or cuda")
    args = parser.parse_args()

    # ---------- 默认图片: 一张异常 + 一张正常 ----------
    default_images = [
        r"datasets/MVTec-AD/weld/test/abnormal/A_DJ-RT-20220621-12_slice_5.png",
        r"datasets/MVTec-AD/weld/test/good/A_DJ-RT-20220621-14_slice_4.png",
    ]
    image_paths = [args.image] if args.image else default_images

    # ---------- 加载模型 ----------
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    fe = wide_resnet50_2(pretrained=True).to(device)
    fe.eval()

    img_transform = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size)),
        transforms.ToTensor(),
        transforms.Lambda(lambda t: (t * 2) - 1),
    ])

    for img_path in image_paths:
        img = Image.open(img_path).convert("RGB")
        x = img_transform(img).unsqueeze(0).to(device)

        # ---------- 加载对应 mask ----------
        p = Path(img_path)
        mask_img = None
        if p.parent.name != "good":
            # MVTec 格式: ground_truth/<defect_type>/<stem>_mask.png
            mask_path = p.parents[2] / "ground_truth" / p.parent.name / f"{p.stem}_mask{p.suffix}"
            if not mask_path.exists():
                # VisA 格式: ground_truth/<defect_type>/<filename>
                mask_path = p.parents[2] / "ground_truth" / p.parent.name / p.name
            if mask_path.exists():
                mask_pil = Image.open(mask_path).convert("L")
                mask_pil = mask_pil.resize((args.image_size, args.image_size), Image.NEAREST)
                import numpy as np
                mask_img = np.array(mask_pil) / 255.0

        # 特征提取
        x_norm = normalize_for_feature_extractor(x)
        with torch.no_grad():
            features = fe(x_norm)  # [layer1, layer2, layer3]

        layer_names = ["Layer1", "Layer2", "Layer3"]
        scores = []
        for feat in features:
            s = _neighbor_anisotropy_score(feat, scales=[1, 2])
            scores.append(s)

        # 多尺度融合 (layer1 + layer2 + layer3)
        target_size = features[0].shape[-2:]
        scores_resized = []
        for s in scores:
            s_up = F.interpolate(s, size=target_size, mode="bilinear", align_corners=False)
            scores_resized.append(s_up)
        fused = (scores_resized[0] + scores_resized[1] + scores_resized[2]) / 3.0

        # ---------- 绘图 ----------
        n_cols = 6
        fig, axes = plt.subplots(1, n_cols, figsize=(28, 4.5))
        fig.suptitle(img_path.split("\\")[-1] if "\\" in img_path else img_path.split("/")[-1],
                     fontsize=13, fontweight="bold")

        # 原图
        img_show = (x[0].cpu().permute(1, 2, 0) + 1) / 2
        img_show = img_show.clamp(0, 1).numpy()
        axes[0].imshow(img_show, cmap="gray")
        axes[0].set_title("Input Image")
        axes[0].axis("off")

        # GT Mask
        if mask_img is not None:
            axes[1].imshow(mask_img, cmap="gray", vmin=0, vmax=1)
            axes[1].set_title("GT Mask")
        else:
            axes[1].text(0.5, 0.5, "No Mask\n(good sample)", ha="center", va="center",
                         fontsize=11, transform=axes[1].transAxes)
            axes[1].set_title("GT Mask")
        axes[1].axis("off")

        # 各层各向异性分数
        for idx, (name, s) in enumerate(zip(layer_names, scores)):
            s_np = s[0, 0].cpu().numpy()
            im = axes[idx + 2].imshow(s_np, cmap="jet", vmin=0)
            h, w = s_np.shape
            axes[idx + 2].set_title(f"{name}  ({h}x{w})\nmin={s_np.min():.3f} max={s_np.max():.3f}")
            axes[idx + 2].axis("off")
            fig.colorbar(im, ax=axes[idx + 2], fraction=0.046, pad=0.04)

        # 融合结果
        fused_np = fused[0, 0].cpu().numpy()
        im = axes[5].imshow(fused_np, cmap="jet", vmin=0)
        axes[5].set_title(f"Fused ({fused_np.shape[0]}x{fused_np.shape[1]})\nmin={fused_np.min():.3f} max={fused_np.max():.3f}")
        axes[5].axis("off")
        fig.colorbar(im, ax=axes[5], fraction=0.046, pad=0.04)

        plt.tight_layout()
        # 保存到 anisotropy_vis/ 目录
        stem = os.path.splitext(os.path.basename(img_path))[0]
        save_path = os.path.join(SAVE_DIR, f"{stem}_anisotropy.png")
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {save_path}")
