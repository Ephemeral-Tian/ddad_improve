from asyncio import constants
from typing import Any
import torch
import torch.nn.functional as F
from unet import *
from dataset import *
from visualize import *
from anomaly_map import *
from metrics import *
from feature_extractor import *
from reconstruction import *
from denoise_attention import DenoiseStepAttention
os.environ['CUDA_VISIBLE_DEVICES'] = "0,1,2"


def _extract_features(images, FE, device):
    """Extract multi-layer features from images in [-1,1]."""
    transform = transforms.Compose([
        transforms.Lambda(lambda t: (t + 1) / 2),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    return FE(transform(images.to(device)))


def _adaptive_reconstruct(x, reconstruction, feature_extractor, dsa_head,
                          config, w):
    """Two-stage adaptive denoising reconstruction.

    Stage 1 (Scout): Low-step reconstruction to get a rough estimate.
    Stage 2 (Deep):  High-step reconstruction for strong denoising.
    Fusion:  x0 = (1 - score) * x0_scout + score * x0_deep
             where score = DenoiseStepAttention output in [0,1].
    """
    dsa_cfg = config.model.get("denoise_attention", {})
    scout_steps = dsa_cfg.get("scout_steps", 100)
    deep_steps = dsa_cfg.get("deep_steps", 500)
    scout_skip = dsa_cfg.get("scout_skip", 10)
    deep_skip = dsa_cfg.get("deep_skip", 10)

    # Stage 1: Scout reconstruction
    x0_scout = reconstruction(x, x, w, start_step=scout_steps, skip=scout_skip)[-1]

    # Get features for original and scout reconstruction
    with torch.no_grad():
        feat_orig = _extract_features(x, feature_extractor, config.model.device)
        feat_scout = _extract_features(x0_scout, feature_extractor, config.model.device)

    # Predict per-region denoising intensity score
    score_map = dsa_head(feat_orig, feat_scout)  # (B, 1, H, W) in [0, 1]

    # Stage 2: Deep reconstruction
    x0_deep = reconstruction(x, x, w, start_step=deep_steps, skip=deep_skip)[-1]

    # Soft fusion: high score → use deep (heavy denoising), low score → use scout
    x0 = (1 - score_map) * x0_scout + score_map * x0_deep

    return x0, score_map, x0_scout, x0_deep


class DDAD:
    def __init__(self, unet, config) -> None:
        self.test_dataset = Dataset_maker(
            root= config.data.data_dir,
            category=config.data.category,
            config = config,
            is_train=False,
        )
        self.testloader = torch.utils.data.DataLoader(
            self.test_dataset,
            batch_size= config.data.test_batch_size,
            shuffle=False,
            num_workers= config.model.num_workers,
            drop_last=False,
        )
        self.unet = unet
        self.config = config
        self.reconstruction = Reconstruction(self.unet, self.config)
        self.transform = transforms.Compose([
                            transforms.CenterCrop((224)), 
                        ])

    def __call__(self) -> Any:
        da_result = domain_adaptation(self.unet, self.config, fine_tune=False)
        # domain_adaptation returns (FE, attn_head|None, dsa_head|None) or FE
        feature_extractor, attn_head, dsa_head = None, None, None
        if isinstance(da_result, tuple):
            feature_extractor, attn_head, dsa_head = da_result
        else:
            feature_extractor = da_result
        feature_extractor.eval()
        if attn_head is not None:
            attn_head.eval()
        if dsa_head is not None:
            dsa_head.eval()

        dsa_enabled = (dsa_head is not None and
                       self.config.model.get("denoise_attention", {}).get("enabled", False))
        
        labels_list = []
        predictions= []
        anomaly_map_list = []
        gt_list = []
        anomaly_map_list_vis = []
        gt_list_vis = []
        reconstructed_list = []
        forward_list = []



        with torch.no_grad():
            for input, gt, labels in self.testloader:
                input = input.to(self.config.model.device)

                # ----- Reconstruction (adaptive or fixed) -----
                if dsa_enabled:
                    x0, score_map, _, _ = _adaptive_reconstruct(
                        input, self.reconstruction, feature_extractor,
                        dsa_head, self.config, self.config.model.w)
                else:
                    x0 = self.reconstruction(input, input, self.config.model.w)[-1]

                anomaly_map = heat_map(x0, input, feature_extractor, self.config, attn_head=attn_head)

                anomaly_map_vis = anomaly_map
                gt_vis = gt

                anomaly_map = self.transform(anomaly_map)
                gt = self.transform(gt)

                forward_list.append(input)
                anomaly_map_list.append(anomaly_map)
                anomaly_map_list_vis.append(anomaly_map_vis)


                gt_list.append(gt)
                gt_list_vis.append(gt_vis)
                reconstructed_list.append(x0)
                for pred, label in zip(anomaly_map, labels):
                    labels_list.append(0 if label == 'good' else 1)
                    predictions.append(torch.max(pred).item())

        
        metric = Metric(labels_list, predictions, anomaly_map_list, gt_list, self.config)
        metric.optimal_threshold()
        if self.config.metrics.auroc:
            print('AUROC: ({:.1f},{:.1f})'.format(metric.image_auroc() * 100, metric.pixel_auroc() * 100))
        if self.config.metrics.pro:
            print('PRO: {:.1f}'.format(metric.pixel_pro() * 100))
        if self.config.metrics.misclassifications:
            metric.miscalssified()
        reconstructed_list = torch.cat(reconstructed_list, dim=0)
        forward_list = torch.cat(forward_list, dim=0)
        anomaly_map_list = torch.cat(anomaly_map_list, dim=0)
        anomaly_map_list_vis = torch.cat(anomaly_map_list_vis, dim=0)
        pred_mask = (anomaly_map_list > metric.threshold).float()
        pred_mask_vis = (anomaly_map_list_vis > metric.threshold).float()
        gt_list = torch.cat(gt_list, dim=0)
        gt_list_vis = torch.cat(gt_list_vis, dim=0)
        if not os.path.exists('results'):
                os.mkdir('results')
        if self.config.metrics.visualisation:
            visualize(forward_list, reconstructed_list, gt_list_vis, pred_mask_vis, anomaly_map_list_vis, self.config.data.category)
