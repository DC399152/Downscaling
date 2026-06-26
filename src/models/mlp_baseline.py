from __future__ import annotations

import torch
from torch import nn


class MLPBaseline(nn.Module):
    """Shared per-height MLP for coarse temporal downscaling."""

    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 2,
        height_count: int = 6,
        context_hours: int = 6,
        target_steps: int = 6,
        hidden_dims: list[int] | tuple[int, ...] = (128, 128),
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.height_count = int(height_count)
        self.context_hours = int(context_hours)
        self.target_steps = int(target_steps)
        input_dim = self.in_channels * self.context_hours
        output_dim = self.out_channels * self.target_steps

        layers: list[nn.Module] = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, int(hidden_dim)))
            layers.append(nn.ReLU(inplace=True))
            if dropout > 0:
                layers.append(nn.Dropout(float(dropout)))
            prev_dim = int(hidden_dim)
        layers.append(nn.Linear(prev_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"Expected x with shape [B,C,H,T], got {tuple(x.shape)}")
        batch_size, channels, height_count, context_hours = x.shape
        if channels != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} input channels, got {channels}")
        if height_count != self.height_count:
            raise ValueError(f"Expected {self.height_count} heights, got {height_count}")
        if context_hours != self.context_hours:
            raise ValueError(f"Expected {self.context_hours} context hours, got {context_hours}")

        x_flat = x.permute(0, 2, 1, 3).reshape(batch_size, height_count, channels * context_hours)
        y_flat = self.net(x_flat)
        y = y_flat.view(batch_size, height_count, self.out_channels, self.target_steps)
        return y.permute(0, 2, 1, 3).contiguous()
