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


def _safe_std(values: torch.Tensor) -> torch.Tensor:
    if values.numel() < 2:
        return values.new_tensor(float("nan"))
    return values.std(unbiased=False)


def _safe_corr(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if a.numel() < 2:
        return a.new_tensor(float("nan"))
    a_centered = a - a.mean()
    b_centered = b - b.mean()
    denom = torch.sqrt((a_centered**2).mean() * (b_centered**2).mean()).clamp_min(1e-12)
    return (a_centered * b_centered).mean() / denom


def compute_residual_metrics(
    pred: torch.Tensor,
    target: torch.Tensor,
    baseline: torch.Tensor,
    mask: torch.Tensor,
) -> dict[str, float]:
    pred_residual = pred - baseline
    true_residual = target - baseline
    pred_v, true_v = _flatten_valid(pred_residual, true_residual, mask)
    err = pred_v - true_v
    pred_std = _safe_std(pred_v)
    true_std = _safe_std(true_v)
    return {
        "Residual_MAE": torch.mean(torch.abs(err)).item() if err.numel() else float("nan"),
        "Residual_RMSE": torch.sqrt(torch.mean(err**2)).item() if err.numel() else float("nan"),
        "Residual_STD_True": true_std.item(),
        "Residual_STD_Pred": pred_std.item(),
        "Residual_STD_Ratio": (pred_std / true_std.clamp_min(1e-12)).item(),
        "Residual_Correlation": _safe_corr(pred_v, true_v).item(),
    }


def compute_anomaly_correlation(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> float:
    mask_f = mask.to(pred.dtype)
    count = mask_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
    pred_mean = (pred * mask_f).sum(dim=-1, keepdim=True) / count
    target_mean = (target * mask_f).sum(dim=-1, keepdim=True) / count
    pred_anomaly = pred - pred_mean
    target_anomaly = target - target_mean
    pred_v, target_v = _flatten_valid(pred_anomaly, target_anomaly, mask)
    return _safe_corr(pred_v, target_v).item()


def compute_metrics(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    baseline: torch.Tensor | None = None,
) -> dict[str, float]:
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
    results = {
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
        "Anomaly_Correlation": compute_anomaly_correlation(pred, target, mask),
    }
    if baseline is not None:
        results.update(compute_residual_metrics(pred, target, baseline, mask))
    return results
