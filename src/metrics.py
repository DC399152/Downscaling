from __future__ import annotations

import numpy as np
import torch


def denormalize_y(y: torch.Tensor, stats: dict | None, norm_method: str) -> torch.Tensor:
    if norm_method == "none":
        return y
    if norm_method == "divide_50":
        return y * 50.0
    if norm_method == "z_score":
        mean = stats["y_mean"].to(y.device).view(1, 2, 1, 1)
        std = stats["y_std"].to(y.device).view(1, 2, 1, 1)
        return y * std + mean
    raise ValueError(f"Unsupported norm_method: {norm_method}")


def _flatten_valid(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return pred[mask], target[mask]


def compute_metrics(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> dict[str, float]:
    pred_v, target_v = _flatten_valid(pred, target, mask)
    err = pred_v - target_v
    mae = torch.mean(torch.abs(err)).item() if err.numel() else float("nan")
    rmse = torch.sqrt(torch.mean(err**2)).item() if err.numel() else float("nan")
    ss_res = torch.sum(err**2)
    ss_tot = torch.sum((target_v - target_v.mean()) ** 2).clamp_min(1e-12)
    r2 = (1.0 - ss_res / ss_tot).item() if err.numel() else float("nan")

    u_mae = torch.mean(torch.abs(pred[:, 0][mask[:, 0]] - target[:, 0][mask[:, 0]])).item()
    v_mae = torch.mean(torch.abs(pred[:, 1][mask[:, 1]] - target[:, 1][mask[:, 1]])).item()
    speed_pred = torch.sqrt(pred[:, 0] ** 2 + pred[:, 1] ** 2)
    speed_target = torch.sqrt(target[:, 0] ** 2 + target[:, 1] ** 2)
    speed_mask = mask[:, 0] & mask[:, 1]
    speed_err = torch.abs(speed_pred[speed_mask] - speed_target[speed_mask])

    t_mask = speed_mask[..., 1:] & speed_mask[..., :-1]
    tg_err = torch.abs((speed_pred[..., 1:] - speed_pred[..., :-1]) - (speed_target[..., 1:] - speed_target[..., :-1]))
    h_mask = speed_mask[:, 1:, :] & speed_mask[:, :-1, :]
    hg_err = torch.abs((speed_pred[:, 1:, :] - speed_pred[:, :-1, :]) - (speed_target[:, 1:, :] - speed_target[:, :-1, :]))

    quantiles = np.percentile(speed_err.detach().cpu().numpy(), [90, 95, 99]) if speed_err.numel() else [np.nan] * 3
    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "U_MAE": u_mae,
        "V_MAE": v_mae,
        "Speed_MAE": speed_err.mean().item() if speed_err.numel() else float("nan"),
        "TimeGradient_MAE": tg_err[t_mask].mean().item() if t_mask.any() else float("nan"),
        "HeightGradient_MAE": hg_err[h_mask].mean().item() if h_mask.any() else float("nan"),
        "P90_speed_error": float(quantiles[0]),
        "P95_speed_error": float(quantiles[1]),
        "P99_speed_error": float(quantiles[2]),
    }
