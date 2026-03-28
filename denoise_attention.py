"""
Denoising Step Attention (DSA) — predicts per-region denoising intensity.

Takes multi-scale features from a *scout* (low-step) reconstruction and
the original image, computes local-contrast-aware attention that outputs a
per-patch score in [0, 1].  The score maps to denoising steps:

    steps(x,y) = max_steps × score(x,y)

High score → suspected anomaly → heavy denoising to "repair" the region.
Low  score → likely normal     → light denoising to preserve detail.

A Gaussian blur is applied to the raw score map before use, providing
soft spatial fusion and eliminating block boundary artifacts.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from kornia.filters import gaussian_blur2d


class DenoiseStepAttention(nn.Module):
    """Predict per-region denoising step scores from multi-scale features.

    The module fuses three cues per feature level:
      1. Absolute difference  |F_orig - F_scout|
      2. Element-wise product  F_orig ⊙ F_scout  (correlation)
      3. Local contrast        diff / AvgPool(diff)  (anomaly locality prior)

    Parameters
    ----------
    in_channels : list[int]
        Channel counts per feature level (e.g. [256, 512, 1024]).
    mid_channels : int
        Internal width after per-level reduction.
    out_size : int
        Output spatial size (matches image_size).
    local_pool_k : int
        Kernel size for the local average pool (locality prior).
    smooth_sigma : float
        Gaussian blur sigma for soft spatial fusion of the output score map.
    """

    def __init__(self, in_channels=None, mid_channels=64, out_size=128,
                 local_pool_k=7, smooth_sigma=4.0):
        super().__init__()
        if in_channels is None:
            in_channels = [256, 512, 1024]

        self.out_size = out_size
        self.smooth_sigma = smooth_sigma

        # Local average pool for contrast computation
        self.local_pool = nn.AvgPool2d(local_pool_k, stride=1,
                                       padding=local_pool_k // 2)

        # Per-level branch: diff + corr + contrast → mid_channels
        self.branches = nn.ModuleList()
        for ch in in_channels:
            self.branches.append(nn.Sequential(
                nn.Conv2d(ch * 3, mid_channels, 1, bias=False),
                nn.BatchNorm2d(mid_channels),
                nn.ReLU(inplace=True),
            ))

        # Gated multi-scale fusion
        total_ch = mid_channels * len(in_channels)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(total_ch, total_ch // 4),
            nn.ReLU(inplace=True),
            nn.Linear(total_ch // 4, total_ch),
            nn.Sigmoid(),
        )

        self.head = nn.Sequential(
            nn.Conv2d(total_ch, mid_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, mid_channels // 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels // 2, 1, 1),
        )

    def forward(self, feat_orig: list, feat_recon: list):
        """
        Parameters
        ----------
        feat_orig  : list[Tensor]  features of original image  [layer1, layer2, layer3]
        feat_recon : list[Tensor]  features of scout reconstruction

        Returns
        -------
        score_map : Tensor  (B, 1, out_size, out_size) in [0, 1]
                    Smoothed per-pixel denoising intensity score.
        """
        reduced = []
        for branch, fo, fr in zip(self.branches, feat_orig, feat_recon):
            diff = torch.abs(fo - fr)
            corr = fo * fr
            local_avg = self.local_pool(diff)
            contrast = diff / (local_avg + 1e-6)

            x = torch.cat([diff, corr, contrast], dim=1)  # (B, 3C, H, W)
            x = branch(x)                                  # (B, mid, H, W)
            x = F.interpolate(x, size=self.out_size,
                              mode='bilinear', align_corners=True)
            reduced.append(x)

        x = torch.cat(reduced, dim=1)                       # (B, total, H, W)

        # Channel-wise gating (SE-style)
        g = self.gate(x).unsqueeze(-1).unsqueeze(-1)         # (B, total, 1, 1)
        x = x * g

        x = self.head(x)                                     # (B, 1, H, W)
        score = torch.sigmoid(x)

        # Soft spatial fusion: Gaussian blur to avoid block boundaries
        if self.smooth_sigma > 0:
            k = 2 * int(4 * self.smooth_sigma + 0.5) + 1
            score = gaussian_blur2d(score,
                                    kernel_size=(k, k),
                                    sigma=(self.smooth_sigma, self.smooth_sigma))

        return score
