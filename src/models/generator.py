from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from .blocks import ResBlock2D


class ContextWindGenerator(nn.Module):
    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 2,
        base_channels: int = 64,
        context_hours: int = 5,
        target_steps: int = 6,
        norm_type: str = "batch",
    ) -> None:
        super().__init__()
        self.context_hours = context_hours
        self.target_steps = target_steps
        self.center_idx = context_hours // 2

        self.initial = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.encoder = nn.Sequential(
            ResBlock2D(base_channels, base_channels, norm_type),
            ResBlock2D(base_channels, base_channels, norm_type),
        )
        self.context_conv = nn.Conv2d(
            base_channels,
            base_channels,
            kernel_size=(3, context_hours),
            padding=(1, 0),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels, kernel_size=1),
            nn.ReLU(inplace=True),
            ResBlock2D(base_channels, base_channels, norm_type),
        )
        self.decoder = nn.Sequential(
            ResBlock2D(base_channels, base_channels, norm_type),
            ResBlock2D(base_channels, base_channels, norm_type),
        )
        self.head = nn.Sequential(
            nn.Conv2d(base_channels, max(base_channels // 2, out_channels), kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(base_channels // 2, out_channels), out_channels, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor, baseline: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.encoder(self.initial(x))
        center = features[:, :, :, self.center_idx : self.center_idx + 1]
        context = self.context_conv(features)
        fused = self.fuse(torch.cat([center, context], dim=1))
        up = F.interpolate(
            fused,
            size=(x.shape[2], self.target_steps),
            mode="bilinear",
            align_corners=False,
        )
        residual = self.head(self.decoder(up))
        y_pred = baseline + residual
        return y_pred, residual
