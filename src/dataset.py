from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import torch
from torch.utils.data import Dataset

from .utils import safe_torch_load


class WindContextDataset(Dataset):
    def __init__(
        self,
        split_file: str | Path,
        stats_path: str | Path | None = None,
        baseline_mode: str = "repeat",
        norm_method: str = "z_score",
        missing_value: float = -999.0,
        use_mask_channels: bool = True,
        use_era5: bool = False,
    ) -> None:
        with open(split_file, "r", encoding="utf-8") as f:
            self.sample_paths = [line.strip() for line in f if line.strip()]
        self.baseline_mode = baseline_mode
        self.norm_method = norm_method
        self.missing_value = float(missing_value)
        self.use_mask_channels = bool(use_mask_channels)
        self.use_era5 = bool(use_era5)
        self.stats = safe_torch_load(stats_path) if stats_path and Path(stats_path).exists() else None

    def __len__(self) -> int:
        return len(self.sample_paths)

    def _normalize_x(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if self.norm_method == "none":
            out = torch.where(mask, x, torch.zeros_like(x))
        elif self.norm_method == "divide_50":
            out = torch.where(mask, x / 50.0, torch.zeros_like(x))
        elif self.norm_method == "z_score":
            mean = self.stats["x_mean"].view(2, 1, 1)
            std = self.stats["x_std"].view(2, 1, 1).clamp_min(1e-6)
            clean = torch.where(mask, x, mean.expand_as(x))
            out = (clean - mean) / std
        else:
            raise ValueError(f"Unsupported norm_method: {self.norm_method}")
        return out

    def _normalize_y_like(self, y: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        if mask is not None:
            mask = mask.bool()
        if self.norm_method == "none":
            out = y.clone() if mask is None else torch.where(mask, y, torch.full_like(y, self.missing_value))
        elif self.norm_method == "divide_50":
            if mask is None:
                out = y / 50.0
            else:
                out = torch.where(mask, y / 50.0, torch.full_like(y, self.missing_value))
        elif self.norm_method == "z_score":
            mean = self.stats["y_mean"].view(2, 1, 1)
            std = self.stats["y_std"].view(2, 1, 1).clamp_min(1e-6)
            if mask is None:
                out = (y - mean) / std
            else:
                clean = torch.where(mask, y, mean.expand_as(y))
                out = torch.where(mask, (clean - mean) / std, torch.full_like(y, self.missing_value))
        else:
            raise ValueError(f"Unsupported norm_method: {self.norm_method}")
        return out

    def _normalize_x_in_y_space(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if self.norm_method == "none":
            out = torch.where(mask, x, torch.zeros_like(x))
        elif self.norm_method == "divide_50":
            out = torch.where(mask, x / 50.0, torch.zeros_like(x))
        elif self.norm_method == "z_score":
            mean = self.stats["y_mean"].view(2, 1, 1)
            std = self.stats["y_std"].view(2, 1, 1).clamp_min(1e-6)
            clean = torch.where(mask, x, mean.expand_as(x))
            out = (clean - mean) / std
        else:
            raise ValueError(f"Unsupported norm_method: {self.norm_method}")
        return out

    def _normalize_baseline(self, baseline: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if self.norm_method == "none":
            return torch.where(mask, baseline, torch.zeros_like(baseline))
        if self.norm_method == "divide_50":
            return torch.where(mask, baseline / 50.0, torch.zeros_like(baseline))
        if self.norm_method == "z_score":
            mean = self.stats["y_mean"].view(2, 1, 1)
            std = self.stats["y_std"].view(2, 1, 1).clamp_min(1e-6)
            clean = torch.where(mask, baseline, mean.expand_as(baseline))
            return (clean - mean) / std
        raise ValueError(f"Unsupported norm_method: {self.norm_method}")

    def _normalize_era5(self, era5: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if self.norm_method == "none":
            return torch.where(mask, era5, torch.zeros_like(era5))
        if self.norm_method == "z_score":
            mean = self.stats["era5_mean"].view(-1, 1, 1)
            std = self.stats["era5_std"].view(-1, 1, 1).clamp_min(1e-6)
            clean = torch.where(mask, era5, mean.expand_as(era5))
            return (clean - mean) / std
        raise ValueError(f"ERA5 normalization only supports norm_method='none' or 'z_score', got {self.norm_method}")

    def __getitem__(self, index: int) -> Dict[str, Any]:
        sample = safe_torch_load(self.sample_paths[index])
        x = sample["X_hourly"].float()
        y = sample["Y_10min"].float()
        mask = sample["valid_mask"].bool()
        x_mask = sample["x_valid_mask"].bool()
        baseline_repeat = sample["baseline_repeat"].float()
        baseline_linear = sample["baseline_linear"].float()
        baseline_raw = baseline_repeat if self.baseline_mode == "repeat" else baseline_linear
        x_normalized = self._normalize_x(x, x_mask)
        x_input = torch.cat([x_normalized, x_mask.float()], dim=0) if self.use_mask_channels else x_normalized
        x_y_space = self._normalize_x_in_y_space(x, x_mask)
        context_alignment = sample.get("context_alignment", "centered")
        center_idx = x_mask.shape[-1] - 1 if context_alignment == "causal_last" else x_mask.shape[-1] // 2
        repeat_mask = x_mask[:, :, center_idx : center_idx + 1].expand_as(baseline_repeat)
        if center_idx + 1 < x_mask.shape[-1]:
            linear_base_mask = x_mask[:, :, center_idx] & x_mask[:, :, center_idx + 1]
            linear_mask = linear_base_mask.unsqueeze(-1).expand_as(baseline_linear)
        else:
            linear_mask = repeat_mask
        baseline_mask = repeat_mask if self.baseline_mode == "repeat" else linear_mask

        item = {
            "x": x_input,
            "x_y_space": x_y_space,
            "y": self._normalize_y_like(y, mask),
            "mask": mask,
            "x_valid_mask": x_mask,
            "baseline": self._normalize_baseline(baseline_raw, baseline_mask),
            "baseline_repeat": self._normalize_baseline(baseline_repeat, repeat_mask),
            "baseline_linear": self._normalize_baseline(baseline_linear, linear_mask),
            "baseline_mask": baseline_mask,
            "baseline_repeat_mask": repeat_mask,
            "baseline_linear_mask": linear_mask,
            "center_time": sample["center_time"],
            "station_id": sample["station_id"],
        }
        if self.use_era5:
            if "era5_pressure" not in sample:
                raise KeyError(f"Sample does not contain era5_pressure: {self.sample_paths[index]}")
            era5 = sample["era5_pressure"].float()
            era5_mask = sample.get("era5_valid_mask", torch.isfinite(era5)).bool()
            item["era5"] = self._normalize_era5(era5, era5_mask)
            item["era5_mask"] = era5_mask
        return item
