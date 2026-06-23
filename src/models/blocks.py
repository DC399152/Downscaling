from __future__ import annotations

import torch
from torch import nn


def make_norm(channels: int, norm_type: str) -> nn.Module:
    if norm_type == "batch":
        return nn.BatchNorm2d(channels)
    if norm_type == "instance":
        return nn.InstanceNorm2d(channels, affine=True)
    if norm_type == "none":
        return nn.Identity()
    raise ValueError(f"Unsupported norm_type: {norm_type}")


class ConvBlock2D(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int] = 3,
        stride: int | tuple[int, int] = 1,
        padding: int | tuple[int, int] = 1,
        norm_type: str = "batch",
        activation: str = "relu",
    ) -> None:
        super().__init__()
        act: nn.Module
        if activation == "relu":
            act = nn.ReLU(inplace=True)
        elif activation == "leaky_relu":
            act = nn.LeakyReLU(0.2, inplace=True)
        else:
            act = nn.Identity()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding),
            make_norm(out_channels, norm_type),
            act,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ResBlock2D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, norm_type: str = "batch") -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.norm1 = make_norm(out_channels, norm_type)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.norm2 = make_norm(out_channels, norm_type)
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, kernel_size=1)
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        out = self.relu(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        return self.relu(out + residual)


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
            raise ValueError("TemporalConvBlock kernel_size must be odd to preserve time length.")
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


class DownBlock2D(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: tuple[int, int] = (1, 2),
        norm_type: str = "batch",
    ) -> None:
        super().__init__()
        self.net = ConvBlock2D(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            norm_type=norm_type,
            activation="leaky_relu",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
