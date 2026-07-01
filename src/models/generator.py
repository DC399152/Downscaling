from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from .blocks import ResBlock2D, make_norm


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


class TemporalConvBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        norm_type: str = "batch",
        kernel_size: int = 5,
        dilation: int = 1,
    ) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("TemporalConvBlock kernel_size must be odd.")
        padding = (0, (kernel_size // 2) * dilation)
        self.conv1 = nn.Conv2d(
            channels,
            channels,
            kernel_size=(1, kernel_size),
            padding=padding,
            dilation=(1, dilation),
        )
        self.norm1 = make_norm(channels, norm_type)
        self.conv2 = nn.Conv2d(
            channels,
            channels,
            kernel_size=(1, kernel_size),
            padding=padding,
            dilation=(1, dilation),
        )
        self.norm2 = make_norm(channels, norm_type)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        return self.relu(out + x)


class TemporalResidualUNetBackbone(nn.Module):
    def __init__(
        self,
        in_channels: int = 4,
        base_channels: int = 64,
        context_hours: int = 6,
        target_steps: int = 6,
        norm_type: str = "batch",
        height_count: int = 6,
        use_learnable_pos_encoding: bool = False,
        use_x_time_pos: bool | None = None,
        use_y_time_pos: bool | None = None,
        use_height_pos: bool | None = None,
    ) -> None:
        super().__init__()
        self.context_hours = int(context_hours)
        self.target_steps = int(target_steps)
        self.height_count = int(height_count)
        self.use_x_time_pos = use_learnable_pos_encoding if use_x_time_pos is None else bool(use_x_time_pos)
        self.use_y_time_pos = use_learnable_pos_encoding if use_y_time_pos is None else bool(use_y_time_pos)
        self.use_height_pos = use_learnable_pos_encoding if use_height_pos is None else bool(use_height_pos)
        self.use_learnable_pos_encoding = self.use_x_time_pos or self.use_y_time_pos or self.use_height_pos
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.x_time_embedding = nn.Embedding(context_hours, base_channels) if self.use_x_time_pos else None
        self.y_time_embedding = nn.Embedding(target_steps, base_channels) if self.use_y_time_pos else None
        self.height_embedding = nn.Embedding(height_count, base_channels) if self.use_height_pos else None
        self.encoder0 = nn.Sequential(
            ResBlock2D(base_channels, base_channels, norm_type),
            ResBlock2D(base_channels, base_channels, norm_type),
        )
        self.down_time = nn.Sequential(
            nn.Conv2d(base_channels, base_channels * 2, kernel_size=3, stride=(1, 2), padding=1),
            nn.ReLU(inplace=True),
        )
        self.encoder1 = nn.Sequential(
            ResBlock2D(base_channels * 2, base_channels * 2, norm_type),
            ResBlock2D(base_channels * 2, base_channels * 2, norm_type),
        )
        self.bottleneck = nn.Sequential(
            TemporalConvBlock(base_channels * 2, norm_type=norm_type, dilation=1),
            TemporalConvBlock(base_channels * 2, norm_type=norm_type, dilation=2),
        )
        self.up_project = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.decoder = nn.Sequential(
            ResBlock2D(base_channels * 2, base_channels, norm_type),
            ResBlock2D(base_channels, base_channels, norm_type),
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self._add_pos_encoding(
            self.stem(x),
            self.x_time_embedding,
            use_time_pos=self.use_x_time_pos,
        )
        skip0 = self.encoder0(features)
        encoded = self.down_time(skip0)
        encoded = self.encoder1(encoded)
        encoded = self.bottleneck(encoded)
        up = F.interpolate(
            encoded,
            size=(x.shape[-2], self.target_steps),
            mode="bilinear",
            align_corners=False,
        )
        up = self.up_project(up)
        up = self._add_pos_encoding(up, self.y_time_embedding, use_time_pos=self.use_y_time_pos)
        if skip0.shape[-2:] != up.shape[-2:]:
            skip0 = F.interpolate(skip0, size=up.shape[-2:], mode="bilinear", align_corners=False)
        return self.decoder(torch.cat([up, skip0], dim=1))


class TemporalResidualUNetGenerator(nn.Module):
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
        self.context_hours = int(context_hours)
        self.target_steps = int(target_steps)
        self.height_count = int(height_count)
        self.context_alignment = context_alignment
        self.use_learnable_pos_encoding = bool(use_learnable_pos_encoding)
        self.use_x_time_pos = bool(use_x_time_pos) if use_x_time_pos is not None else False
        self.use_y_time_pos = bool(use_y_time_pos) if use_y_time_pos is not None else False
        self.use_height_pos = bool(use_height_pos) if use_height_pos is not None else False

        self.backbone = TemporalResidualUNetBackbone(
            in_channels=in_channels,
            base_channels=base_channels,
            context_hours=context_hours,
            target_steps=target_steps,
            norm_type=norm_type,
            height_count=height_count,
            use_learnable_pos_encoding=use_learnable_pos_encoding,
            use_x_time_pos=use_x_time_pos,
            use_y_time_pos=use_y_time_pos,
            use_height_pos=use_height_pos,
        )
        self.residual_head = nn.Sequential(
            ResBlock2D(base_channels + out_channels, base_channels, norm_type),
            ResBlock2D(base_channels, base_channels, norm_type),
            nn.Conv2d(base_channels, out_channels, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor, baseline: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        decoded_feature = self.backbone(x)
        if decoded_feature.shape[-2:] != baseline.shape[-2:]:
            decoded_feature = F.interpolate(
                decoded_feature,
                size=baseline.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        residual_input = torch.cat([decoded_feature, baseline], dim=1)
        residual = self.residual_head(residual_input)
        pred = baseline + residual
        return pred, residual


class TemporalUNetDirectGenerator(nn.Module):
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
        self.context_hours = int(context_hours)
        self.target_steps = int(target_steps)
        self.height_count = int(height_count)
        self.context_alignment = context_alignment
        self.use_learnable_pos_encoding = bool(use_learnable_pos_encoding)
        self.use_x_time_pos = bool(use_x_time_pos) if use_x_time_pos is not None else False
        self.use_y_time_pos = bool(use_y_time_pos) if use_y_time_pos is not None else False
        self.use_height_pos = bool(use_height_pos) if use_height_pos is not None else False

        self.backbone = TemporalResidualUNetBackbone(
            in_channels=in_channels,
            base_channels=base_channels,
            context_hours=context_hours,
            target_steps=target_steps,
            norm_type=norm_type,
            height_count=height_count,
            use_learnable_pos_encoding=use_learnable_pos_encoding,
            use_x_time_pos=use_x_time_pos,
            use_y_time_pos=use_y_time_pos,
            use_height_pos=use_height_pos,
        )
        self.prediction_head = nn.Sequential(
            ResBlock2D(base_channels, base_channels, norm_type),
            ResBlock2D(base_channels, base_channels, norm_type),
            nn.Conv2d(base_channels, out_channels, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor, baseline: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        decoded_feature = self.backbone(x)
        pred = self.prediction_head(decoded_feature)
        if baseline is None:
            residual = pred
        else:
            if pred.shape[-2:] != baseline.shape[-2:]:
                pred = F.interpolate(pred, size=baseline.shape[-2:], mode="bilinear", align_corners=False)
            residual = pred - baseline
        return pred, residual


class PhysicalEmbedding2D(nn.Module):
    def __init__(
        self,
        channels: int,
        height_values: list[float] | tuple[float, ...],
        context_hours: int = 6,
        target_steps: int = 6,
    ) -> None:
        super().__init__()
        self.context_hours = int(context_hours)
        self.target_steps = int(target_steps)
        heights = torch.as_tensor(height_values, dtype=torch.float32).view(-1)
        if heights.numel() < 1:
            raise ValueError("height_values must contain at least one height.")
        height_center = heights.mean()
        height_scale = heights.std(unbiased=False).clamp_min(1.0)
        self.register_buffer("height_coord", ((heights - height_center) / height_scale).view(1, 1, -1, 1))
        if self.context_hours > 1:
            x_time = torch.linspace(-1.0, 0.0, self.context_hours)
        else:
            x_time = torch.zeros(self.context_hours)
        if self.target_steps > 1:
            y_time = torch.linspace(0.0, 1.0, self.target_steps)
        else:
            y_time = torch.zeros(self.target_steps)
        self.register_buffer("x_time_coord", x_time.view(1, 1, 1, -1))
        self.register_buffer("y_time_coord", y_time.view(1, 1, 1, -1))
        self.height_proj = nn.Linear(1, channels)
        self.x_time_proj = nn.Linear(1, channels)
        self.y_time_proj = nn.Linear(1, channels)

    def _height_pos(self, dtype: torch.dtype) -> torch.Tensor:
        height = self.height_proj(self.height_coord.permute(0, 2, 3, 1))
        return height.permute(0, 3, 1, 2).to(dtype)

    def _time_pos(self, coord: torch.Tensor, proj: nn.Linear, dtype: torch.dtype) -> torch.Tensor:
        time = proj(coord.permute(0, 3, 2, 1))
        return time.permute(0, 3, 2, 1).to(dtype)

    def add_context(self, features: torch.Tensor) -> torch.Tensor:
        if features.shape[-2] != self.height_coord.shape[-2]:
            raise ValueError(
                f"Expected {self.height_coord.shape[-2]} height levels, got {features.shape[-2]}."
            )
        if features.shape[-1] != self.context_hours:
            raise ValueError(f"Expected {self.context_hours} context steps, got {features.shape[-1]}.")
        return features + self._height_pos(features.dtype) + self._time_pos(
            self.x_time_coord,
            self.x_time_proj,
            features.dtype,
        )

    def add_target(self, features: torch.Tensor) -> torch.Tensor:
        if features.shape[-2] != self.height_coord.shape[-2]:
            raise ValueError(
                f"Expected {self.height_coord.shape[-2]} height levels, got {features.shape[-2]}."
            )
        if features.shape[-1] != self.target_steps:
            raise ValueError(f"Expected {self.target_steps} target steps, got {features.shape[-1]}.")
        return features + self._height_pos(features.dtype) + self._time_pos(
            self.y_time_coord,
            self.y_time_proj,
            features.dtype,
        )

    def add_target_time(self, features: torch.Tensor) -> torch.Tensor:
        if features.shape[-1] != self.target_steps:
            raise ValueError(f"Expected {self.target_steps} target steps, got {features.shape[-1]}.")
        return features + self._time_pos(self.y_time_coord, self.y_time_proj, features.dtype)


class HeightTimeFactorizedBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        height_count: int = 6,
        context_hours: int = 6,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.height_norm = nn.LayerNorm(height_count)
        self.height_mixer = nn.Sequential(
            nn.Linear(height_count, height_count),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(height_count, height_count),
        )
        self.time_norm = nn.LayerNorm(context_hours)
        self.time_mixer = nn.Sequential(
            nn.Linear(context_hours, context_hours),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(context_hours, context_hours),
        )
        self.channel_norm = nn.GroupNorm(1, channels)
        self.channel_mixer = nn.Sequential(
            nn.Conv2d(channels, channels * 2, kernel_size=1),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Conv2d(channels * 2, channels, kernel_size=1),
        )

    def _height_mix(self, x: torch.Tensor) -> torch.Tensor:
        height_tokens = x.permute(0, 1, 3, 2)
        height_tokens = height_tokens + self.height_mixer(self.height_norm(height_tokens))
        return height_tokens.permute(0, 1, 3, 2)

    def _time_mix(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.time_mixer(self.time_norm(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        height_after_time = self._height_mix(self._time_mix(x))
        time_after_height = self._time_mix(self._height_mix(x))
        x = 0.5 * (height_after_time + time_after_height)
        x = x + self.channel_mixer(self.channel_norm(x))
        return x


class HeightTimeFactorizedGenerator(nn.Module):
    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 2,
        hidden_channels: int = 64,
        height_count: int = 6,
        context_hours: int = 6,
        target_steps: int = 6,
        height_values: list[float] | tuple[float, ...] | None = None,
        num_blocks: int = 3,
        dropout: float = 0.0,
        use_height_attention: bool = False,
    ) -> None:
        super().__init__()
        self.out_channels = int(out_channels)
        self.height_count = int(height_count)
        self.context_hours = int(context_hours)
        self.target_steps = int(target_steps)
        self.use_height_attention = bool(use_height_attention)
        if self.context_hours != self.target_steps:
            raise ValueError("HeightTimeFactorizedGenerator v5 requires context_hours == target_steps.")
        if self.use_height_attention:
            raise ValueError("use_height_attention is reserved for a later experiment and must be false in v5.")
        if height_values is None:
            height_values = list(range(self.height_count))
        if len(height_values) != self.height_count:
            raise ValueError(f"Expected {self.height_count} height_values, got {len(height_values)}.")

        self.input_proj = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=1),
            nn.GELU(),
        )
        self.physical_embedding = PhysicalEmbedding2D(
            hidden_channels,
            height_values,
            context_hours=context_hours,
            target_steps=target_steps,
        )
        self.blocks = nn.Sequential(
            *[
                HeightTimeFactorizedBlock(
                    hidden_channels,
                    height_count=height_count,
                    context_hours=context_hours,
                    dropout=dropout,
                )
                for _ in range(int(num_blocks))
            ]
        )
        self.coarse_head = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=1),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Conv2d(hidden_channels, out_channels, kernel_size=1),
        )
        self.residual_head = nn.Sequential(
            nn.Conv2d(hidden_channels + out_channels, hidden_channels, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Conv2d(hidden_channels, out_channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor, baseline: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.input_proj(x)
        features = self.physical_embedding.add_context(features)
        encoded = self.blocks(features)
        coarse_features = self.physical_embedding.add_target_time(encoded)
        coarse_pred = self.coarse_head(coarse_features)
        residual_input = torch.cat([coarse_pred, encoded], dim=1)
        residual = self.residual_head(residual_input)
        pred = coarse_pred + residual
        return pred, residual
