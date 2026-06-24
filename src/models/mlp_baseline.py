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


class HeightAttentionMLPBaseline(nn.Module):
    """Per-height temporal MLP followed by height-wise self-attention."""

    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 2,
        height_count: int = 6,
        context_hours: int = 6,
        target_steps: int = 6,
        d_model: int = 128,
        temporal_hidden_dims: list[int] | tuple[int, ...] = (128,),
        output_hidden_dims: list[int] | tuple[int, ...] = (128,),
        num_attention_layers: int = 1,
        num_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.height_count = int(height_count)
        self.context_hours = int(context_hours)
        self.target_steps = int(target_steps)
        self.d_model = int(d_model)

        temporal_layers: list[nn.Module] = []
        prev_dim = self.in_channels * self.context_hours
        for hidden_dim in temporal_hidden_dims:
            temporal_layers.append(nn.Linear(prev_dim, int(hidden_dim)))
            temporal_layers.append(nn.ReLU(inplace=True))
            if dropout > 0:
                temporal_layers.append(nn.Dropout(float(dropout)))
            prev_dim = int(hidden_dim)
        temporal_layers.append(nn.Linear(prev_dim, self.d_model))
        self.temporal_mlp = nn.Sequential(*temporal_layers)

        self.height_embedding = nn.Embedding(self.height_count, self.d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=int(num_heads),
            dim_feedforward=self.d_model * 4,
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.height_encoder = nn.TransformerEncoder(encoder_layer, num_layers=int(num_attention_layers))

        output_layers: list[nn.Module] = []
        prev_dim = self.d_model
        for hidden_dim in output_hidden_dims:
            output_layers.append(nn.Linear(prev_dim, int(hidden_dim)))
            output_layers.append(nn.ReLU(inplace=True))
            if dropout > 0:
                output_layers.append(nn.Dropout(float(dropout)))
            prev_dim = int(hidden_dim)
        output_layers.append(nn.Linear(prev_dim, self.out_channels * self.target_steps))
        self.output_mlp = nn.Sequential(*output_layers)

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

        tokens = x.permute(0, 2, 1, 3).reshape(batch_size, height_count, channels * context_hours)
        tokens = self.temporal_mlp(tokens)
        height_ids = torch.arange(height_count, device=x.device)
        tokens = tokens + self.height_embedding(height_ids).unsqueeze(0).to(tokens.dtype)
        tokens = self.height_encoder(tokens)
        y_flat = self.output_mlp(tokens)
        y = y_flat.view(batch_size, height_count, self.out_channels, self.target_steps)
        return y.permute(0, 2, 1, 3).contiguous()


class HeightConvMLPBaseline(nn.Module):
    """Shared temporal MLP with local Conv1D mixing over neighboring heights."""

    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 2,
        height_count: int = 6,
        context_hours: int = 6,
        target_steps: int = 6,
        d_model: int = 128,
        temporal_hidden_dims: list[int] | tuple[int, ...] = (128,),
        output_hidden_dims: list[int] | tuple[int, ...] = (128,),
        conv_layers: int = 2,
        conv_kernel_size: int = 3,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.height_count = int(height_count)
        self.context_hours = int(context_hours)
        self.target_steps = int(target_steps)
        self.d_model = int(d_model)

        temporal_layers: list[nn.Module] = []
        prev_dim = self.in_channels * self.context_hours
        for hidden_dim in temporal_hidden_dims:
            temporal_layers.append(nn.Linear(prev_dim, int(hidden_dim)))
            temporal_layers.append(nn.ReLU(inplace=True))
            if dropout > 0:
                temporal_layers.append(nn.Dropout(float(dropout)))
            prev_dim = int(hidden_dim)
        temporal_layers.append(nn.Linear(prev_dim, self.d_model))
        self.temporal_mlp = nn.Sequential(*temporal_layers)

        if conv_kernel_size % 2 == 0:
            raise ValueError("conv_kernel_size must be odd to preserve height length with symmetric padding.")
        padding = conv_kernel_size // 2
        conv_blocks: list[nn.Module] = []
        for _ in range(int(conv_layers)):
            conv_blocks.append(nn.Conv1d(self.d_model, self.d_model, kernel_size=int(conv_kernel_size), padding=padding))
            conv_blocks.append(nn.ReLU(inplace=True))
            if dropout > 0:
                conv_blocks.append(nn.Dropout(float(dropout)))
        self.height_mixer = nn.Sequential(*conv_blocks)

        output_layers: list[nn.Module] = []
        prev_dim = self.d_model
        for hidden_dim in output_hidden_dims:
            output_layers.append(nn.Linear(prev_dim, int(hidden_dim)))
            output_layers.append(nn.ReLU(inplace=True))
            if dropout > 0:
                output_layers.append(nn.Dropout(float(dropout)))
            prev_dim = int(hidden_dim)
        output_layers.append(nn.Linear(prev_dim, self.out_channels * self.target_steps))
        self.output_mlp = nn.Sequential(*output_layers)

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

        tokens = x.permute(0, 2, 1, 3).reshape(batch_size, height_count, channels * context_hours)
        tokens = self.temporal_mlp(tokens)
        mixed = self.height_mixer(tokens.transpose(1, 2)).transpose(1, 2)
        tokens = tokens + mixed
        y_flat = self.output_mlp(tokens)
        y = y_flat.view(batch_size, height_count, self.out_channels, self.target_steps)
        return y.permute(0, 2, 1, 3).contiguous()


class TimeEmbeddingMLPBaseline(nn.Module):
    """Shared per-height MLP with learnable input/output time embeddings."""

    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 2,
        height_count: int = 6,
        context_hours: int = 6,
        target_steps: int = 6,
        d_model: int = 128,
        context_hidden_dims: list[int] | tuple[int, ...] = (128,),
        output_hidden_dims: list[int] | tuple[int, ...] = (128,),
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.height_count = int(height_count)
        self.context_hours = int(context_hours)
        self.target_steps = int(target_steps)
        self.d_model = int(d_model)

        self.input_projection = nn.Linear(self.in_channels, self.d_model)
        self.x_time_embedding = nn.Embedding(self.context_hours, self.d_model)
        self.y_time_embedding = nn.Embedding(self.target_steps, self.d_model)

        context_layers: list[nn.Module] = []
        prev_dim = self.context_hours * self.d_model
        for hidden_dim in context_hidden_dims:
            context_layers.append(nn.Linear(prev_dim, int(hidden_dim)))
            context_layers.append(nn.ReLU(inplace=True))
            if dropout > 0:
                context_layers.append(nn.Dropout(float(dropout)))
            prev_dim = int(hidden_dim)
        context_layers.append(nn.Linear(prev_dim, self.d_model))
        self.context_mlp = nn.Sequential(*context_layers)

        output_layers: list[nn.Module] = []
        prev_dim = self.d_model
        for hidden_dim in output_hidden_dims:
            output_layers.append(nn.Linear(prev_dim, int(hidden_dim)))
            output_layers.append(nn.ReLU(inplace=True))
            if dropout > 0:
                output_layers.append(nn.Dropout(float(dropout)))
            prev_dim = int(hidden_dim)
        output_layers.append(nn.Linear(prev_dim, self.out_channels))
        self.output_head = nn.Sequential(*output_layers)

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

        tokens = x.permute(0, 2, 3, 1).contiguous()
        tokens = self.input_projection(tokens)
        x_time_ids = torch.arange(context_hours, device=x.device)
        tokens = tokens + self.x_time_embedding(x_time_ids).view(1, 1, context_hours, self.d_model).to(tokens.dtype)
        context = self.context_mlp(tokens.reshape(batch_size, height_count, context_hours * self.d_model))

        y_time_ids = torch.arange(self.target_steps, device=x.device)
        y_tokens = context.unsqueeze(2) + self.y_time_embedding(y_time_ids).view(1, 1, self.target_steps, self.d_model).to(context.dtype)
        y = self.output_head(y_tokens)
        return y.permute(0, 3, 1, 2).contiguous()


class ERA5FusionMLPBaseline(nn.Module):
    """Per-height wind MLP fused with station-nearest ERA5 pressure-level context."""

    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 2,
        height_count: int = 6,
        context_hours: int = 6,
        target_steps: int = 6,
        d_model: int = 128,
        era5_channels: int = 2,
        era5_pressure_count: int = 5,
        wind_hidden_dims: list[int] | tuple[int, ...] = (128,),
        era5_hidden_dims: list[int] | tuple[int, ...] = (128,),
        fusion_hidden_dims: list[int] | tuple[int, ...] = (128,),
        output_hidden_dims: list[int] | tuple[int, ...] = (128,),
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.height_count = int(height_count)
        self.context_hours = int(context_hours)
        self.target_steps = int(target_steps)
        self.d_model = int(d_model)
        self.era5_channels = int(era5_channels)
        self.era5_pressure_count = int(era5_pressure_count)

        self.wind_mlp = self._make_mlp(
            self.in_channels * self.context_hours,
            self.d_model,
            wind_hidden_dims,
            dropout,
        )
        self.era5_mlp = self._make_mlp(
            self.era5_channels * self.era5_pressure_count * self.context_hours,
            self.d_model,
            era5_hidden_dims,
            dropout,
        )
        self.fusion_mlp = self._make_mlp(
            self.d_model * 2,
            self.d_model,
            fusion_hidden_dims,
            dropout,
        )
        self.output_mlp = self._make_mlp(
            self.d_model,
            self.out_channels * self.target_steps,
            output_hidden_dims,
            dropout,
        )

    @staticmethod
    def _make_mlp(
        input_dim: int,
        output_dim: int,
        hidden_dims: list[int] | tuple[int, ...],
        dropout: float,
    ) -> nn.Sequential:
        layers: list[nn.Module] = []
        prev_dim = int(input_dim)
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, int(hidden_dim)))
            layers.append(nn.ReLU(inplace=True))
            if dropout > 0:
                layers.append(nn.Dropout(float(dropout)))
            prev_dim = int(hidden_dim)
        layers.append(nn.Linear(prev_dim, int(output_dim)))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, era5: torch.Tensor | None = None) -> torch.Tensor:
        if era5 is None:
            raise ValueError("ERA5FusionMLPBaseline requires era5 input.")
        if x.ndim != 4:
            raise ValueError(f"Expected x with shape [B,C,H,T], got {tuple(x.shape)}")
        if era5.ndim != 4:
            raise ValueError(f"Expected era5 with shape [B,C,P,T], got {tuple(era5.shape)}")
        batch_size, channels, height_count, context_hours = x.shape
        era5_batch, era5_channels, pressure_count, era5_context = era5.shape
        if channels != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} input channels, got {channels}")
        if height_count != self.height_count:
            raise ValueError(f"Expected {self.height_count} heights, got {height_count}")
        if context_hours != self.context_hours:
            raise ValueError(f"Expected {self.context_hours} context hours, got {context_hours}")
        if era5_batch != batch_size:
            raise ValueError("x and era5 batch sizes do not match.")
        if era5_channels != self.era5_channels:
            raise ValueError(f"Expected {self.era5_channels} ERA5 channels, got {era5_channels}")
        if pressure_count != self.era5_pressure_count:
            raise ValueError(f"Expected {self.era5_pressure_count} pressure levels, got {pressure_count}")
        if era5_context != self.context_hours:
            raise ValueError(f"Expected {self.context_hours} ERA5 context steps, got {era5_context}")

        wind_flat = x.permute(0, 2, 1, 3).reshape(batch_size, height_count, channels * context_hours)
        wind_tokens = self.wind_mlp(wind_flat)
        era5_token = self.era5_mlp(era5.reshape(batch_size, -1))
        era5_tokens = era5_token.unsqueeze(1).expand(-1, height_count, -1)
        fused = self.fusion_mlp(torch.cat([wind_tokens, era5_tokens], dim=-1))
        y_flat = self.output_mlp(fused)
        y = y_flat.view(batch_size, height_count, self.out_channels, self.target_steps)
        return y.permute(0, 2, 1, 3).contiguous()
