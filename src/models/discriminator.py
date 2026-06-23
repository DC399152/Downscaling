from __future__ import annotations

import torch
from torch import nn

from .blocks import DownBlock2D, ResBlock2D


class WindProfileDiscriminator(nn.Module):
    def __init__(
        self,
        base_channels: int = 64,
        context_hours: int = 5,
        norm_type: str = "batch",
        noise_std: float = 0.01,
        context_alignment: str = "centered",
    ) -> None:
        super().__init__()
        if context_alignment == "causal_last":
            self.center_idx = context_hours - 1
        elif context_alignment == "centered":
            self.center_idx = context_hours // 2
        else:
            raise ValueError(f"Unsupported context_alignment: {context_alignment}")
        self.noise_std = noise_std
        self.net = nn.Sequential(
            nn.Conv2d(4, base_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            DownBlock2D(base_channels, base_channels * 2, stride=(1, 2), norm_type=norm_type),
            ResBlock2D(base_channels * 2, base_channels * 2, norm_type=norm_type),
            DownBlock2D(base_channels * 2, base_channels * 4, stride=(1, 2), norm_type=norm_type),
            ResBlock2D(base_channels * 4, base_channels * 4, norm_type=norm_type),
            nn.Conv2d(base_channels * 4, 1, kernel_size=3, padding=1),
        )

    def forward(self, x_cond: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x_center = x_cond[:, :2, :, self.center_idx : self.center_idx + 1]
        x_center_up = x_center.repeat(1, 1, 1, y.shape[-1])
        d_input = torch.cat([y, x_center_up], dim=1)
        if self.training and self.noise_std > 0:
            d_input = d_input + torch.randn_like(d_input) * self.noise_std
        return self.net(d_input)
