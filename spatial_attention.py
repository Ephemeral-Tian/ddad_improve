"""
Spatial Attention Head for anomaly-aware feature weighting.

Takes multi-scale feature *differences* from the backbone (original vs
reconstructed) and produces a single-channel spatial attention map [0, 1].
Trained with synthetic anomaly GT masks during domain adaptation;
used at inference to weight the anomaly map.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialAttentionHead(nn.Module):
    """Lightweight spatial attention module.

    Architecture
    ------------
    For each layer feature diff → 1×1 conv reduce → shared resolution →
    concat → 3×3 conv → 3×3 conv → 1×1 conv → Sigmoid → attention map (B,1,H,W)

    Parameters
    ----------
    in_channels : list[int]
        Channel counts for each input feature level.
        Default for wide_resnet50_2: [256, 512, 1024]
    mid_channels : int
        Internal channel width after the 1×1 reduction.
    out_size : int
        Output spatial resolution (should match image_size).
    """

    def __init__(self, in_channels=None, mid_channels=64, out_size=128):
        super().__init__()
        if in_channels is None:
            in_channels = [256, 512, 1024]

        # Per-level 1×1 channel reduction
        self.reducers = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(ch, mid_channels, 1, bias=False),
                nn.BatchNorm2d(mid_channels),
                nn.ReLU(inplace=True),
            )
            for ch in in_channels
        ])

        # Fusion conv after concat of all levels
        total_ch = mid_channels * len(in_channels)
        self.fusion = nn.Sequential(
            nn.Conv2d(total_ch, mid_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, mid_channels // 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels // 2, 1, 1),
        )

        self.out_size = out_size

    def forward(self, feat_diffs: list):
        """
        Parameters
        ----------
        feat_diffs : list[Tensor]
            Per-layer absolute feature differences ``|F(orig) - F(recon)|``.
            Each tensor has shape (B, C_i, H_i, W_i).

        Returns
        -------
        attn_map : Tensor  (B, 1, out_size, out_size) in [0, 1]
        """
        reduced = []
        for reducer, diff in zip(self.reducers, feat_diffs):
            r = reducer(diff)
            r = F.interpolate(r, size=self.out_size, mode='bilinear', align_corners=True)
            reduced.append(r)

        x = torch.cat(reduced, dim=1)
        x = self.fusion(x)
        return torch.sigmoid(x)
