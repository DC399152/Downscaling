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
        context_hours: int = 6,
        target_steps: int = 6,
        norm_type: str = "batch",
        context_alignment: str = "causal_last",
        use_learnable_pos_encoding: bool = False,
        height_count: int = 6,
        use_x_time_pos: bool | None = None,
        use_y_time_pos: bool | None = None,
        use_height_pos: bool | None = None,
    ) -> None:
        super().__init__()
        self.context_hours = context_hours
        self.target_steps = target_steps
        self.use_x_time_pos = use_learnable_pos_encoding if use_x_time_pos is None else use_x_time_pos
        self.use_y_time_pos = use_learnable_pos_encoding if use_y_time_pos is None else use_y_time_pos
        self.use_height_pos = use_learnable_pos_encoding if use_height_pos is None else use_height_pos
        self.use_learnable_pos_encoding = self.use_x_time_pos or self.use_y_time_pos or self.use_height_pos
        self.height_count = height_count
        if context_alignment == "causal_last":
            self.center_idx = context_hours - 1
        elif context_alignment == "centered":
            self.center_idx = context_hours // 2
        else:
            raise ValueError(f"Unsupported context_alignment: {context_alignment}")

        self.initial = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.x_time_embedding = nn.Embedding(context_hours, base_channels) if self.use_x_time_pos else None
        self.y_time_embedding = nn.Embedding(target_steps, base_channels) if self.use_y_time_pos else None
        self.height_embedding = nn.Embedding(height_count, base_channels) if self.use_height_pos else None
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

    def _add_pos_encoding(
        self,
        features: torch.Tensor,
        time_embedding: nn.Embedding | None,
        *,
        use_time_pos: bool,
    ) -> torch.Tensor:
        if not use_time_pos and not self.use_height_pos:
            return features
        _, channels, height_count, time_count = features.shape
        if height_count > self.height_count:
            raise ValueError(f"Input height_count={height_count} exceeds configured height_count={self.height_count}.")
        device = features.device
        out = features
        if self.use_height_pos:
            if self.height_embedding is None:
                raise RuntimeError("Height position embedding is not initialized.")
            height_ids = torch.arange(height_count, device=device)
            height_pos = self.height_embedding(height_ids).transpose(0, 1).view(1, channels, height_count, 1)
            out = out + height_pos.to(features.dtype)
        if use_time_pos:
            if time_embedding is None:
                raise RuntimeError("Time position embedding is not initialized.")
            time_ids = torch.arange(time_count, device=device)
            time_pos = time_embedding(time_ids).transpose(0, 1).view(1, channels, 1, time_count)
            out = out + time_pos.to(features.dtype)
        return out

    def forward(self, x: torch.Tensor, baseline: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self._add_pos_encoding(
            self.initial(x),
            self.x_time_embedding,
            use_time_pos=self.use_x_time_pos,
        )
        features = self.encoder(features)
        center = features[:, :, :, self.center_idx : self.center_idx + 1]
        context = self.context_conv(features)
        fused = self.fuse(torch.cat([center, context], dim=1))
        up = F.interpolate(
            fused,
            size=(x.shape[2], self.target_steps),
            mode="bilinear",
            align_corners=False,
        )
        up = self._add_pos_encoding(up, self.y_time_embedding, use_time_pos=self.use_y_time_pos)
        residual = self.head(self.decoder(up))
        y_pred = baseline + residual
        return y_pred, residual
