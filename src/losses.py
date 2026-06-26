from __future__ import annotations

import torch
import torch.nn.functional as F


def _masked_reduce(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask_f = mask.to(values.dtype)
    return (values * mask_f).sum() / mask_f.sum().clamp_min(1.0)


def masked_l1(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    valid = mask.bool()
    if not valid.any():
        return pred.new_tensor(0.0)
    return torch.abs(pred[valid] - target[valid]).mean()


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    valid = mask.bool()
    if not valid.any():
        return pred.new_tensor(0.0)
    return ((pred[valid] - target[valid]) ** 2).mean()


def masked_time_gradient_l1(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if pred.shape[-1] < 2:
        return pred.new_tensor(0.0)
    grad_pred = pred[..., 1:] - pred[..., :-1]
    grad_target = target[..., 1:] - target[..., :-1]
    grad_mask = mask[..., 1:] & mask[..., :-1]
    return masked_l1(grad_pred, grad_target, grad_mask)


def masked_fluctuation_l1(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Compare within-sequence anomalies after removing each series' masked time mean."""
    mask_f = mask.to(pred.dtype)
    count = mask_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
    pred_mean = (pred * mask_f).sum(dim=-1, keepdim=True) / count
    target_mean = (target * mask_f).sum(dim=-1, keepdim=True) / count
    pred_fluct = pred - pred_mean
    target_fluct = target - target_mean
    return masked_l1(pred_fluct, target_fluct, mask)


def masked_height_gradient_l1(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if pred.shape[-2] < 2:
        return pred.new_tensor(0.0)
    grad_pred = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    grad_target = target[:, :, 1:, :] - target[:, :, :-1, :]
    grad_mask = mask[:, :, 1:, :] & mask[:, :, :-1, :]
    return masked_l1(grad_pred, grad_target, grad_mask)


def masked_vertical_shear_l1(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    heights: list[float] | tuple[float, ...] | torch.Tensor,
) -> torch.Tensor:
    if pred.shape[-2] < 2:
        return pred.new_tensor(0.0)
    height_values = torch.as_tensor(heights, dtype=pred.dtype, device=pred.device).view(-1)
    if height_values.numel() != pred.shape[-2]:
        raise ValueError(f"Expected {pred.shape[-2]} shear heights, got {height_values.numel()}.")
    dz = (height_values[1:] - height_values[:-1]).view(1, 1, -1, 1)
    if torch.any(torch.abs(dz) < 1e-6):
        raise ValueError("Vertical shear heights must be strictly separated.")
    shear_pred = (pred[:, :, 1:, :] - pred[:, :, :-1, :]) / dz
    shear_target = (target[:, :, 1:, :] - target[:, :, :-1, :]) / dz
    shear_mask = mask[:, :, 1:, :] & mask[:, :, :-1, :]
    return masked_l1(shear_pred, shear_target, shear_mask)


def hourly_consistency_loss(
    pred: torch.Tensor,
    x_hourly_y_space: torch.Tensor,
    mask: torch.Tensor,
    x_valid_mask: torch.Tensor | None = None,
    mode: str = "mean",
    context_alignment: str = "centered",
) -> torch.Tensor:
    if mode != "mean":
        raise ValueError(f"Unsupported hourly consistency mode: {mode}")
    center_idx = x_hourly_y_space.shape[-1] - 1 if context_alignment == "causal_last" else x_hourly_y_space.shape[-1] // 2
    pred_hourly = pred.mean(dim=-1)
    x_center = x_hourly_y_space[:, : pred.shape[1], :, center_idx]
    valid_ratio = mask.float().mean(dim=-1)
    cons_mask = valid_ratio >= 0.999
    if x_valid_mask is not None:
        cons_mask = cons_mask & x_valid_mask[:, : pred.shape[1], :, center_idx]
    return masked_l1(pred_hourly, x_center, cons_mask)


def generator_pretrain_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    x_hourly_y_space: torch.Tensor,
    mask: torch.Tensor,
    weights: dict,
    x_valid_mask: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    baseline: torch.Tensor | None = None,
    residual_mean: torch.Tensor | None = None,
    residual_std: torch.Tensor | None = None,
    residual_mode: str = "direct",
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    l1 = masked_l1(pred, target, mask)
    mse = masked_mse(pred, target, mask)
    cons = hourly_consistency_loss(
        pred,
        x_hourly_y_space,
        mask,
        x_valid_mask,
        weights.get("hourly_consistency_mode", "mean"),
        weights.get("context_alignment", "centered"),
    )
    tgrad = masked_time_gradient_l1(pred, target, mask)
    hgrad = masked_height_gradient_l1(pred, target, mask)
    res_z = pred.new_tensor(0.0)
    if residual is not None and baseline is not None and residual_mode == "z_score":
        if residual_mean is None or residual_std is None:
            raise ValueError("residual_mean and residual_std are required when residual_mode='z_score'.")
        true_residual = target - baseline
        true_residual_z = (true_residual - residual_mean.to(true_residual.device, true_residual.dtype)) / residual_std.to(
            true_residual.device, true_residual.dtype
        ).clamp_min(1e-6)
        res = masked_l1(pred, target, mask)
        res_z = masked_l1(residual, true_residual_z, mask)
    elif residual is not None and baseline is not None:
        true_residual = target - baseline
        res = masked_l1(residual, true_residual, mask)
    else:
        res = pred.new_tensor(0.0)
    total = (
        float(weights["lambda_l1"]) * l1
        + float(weights["lambda_mse"]) * mse
        + float(weights["lambda_cons"]) * cons
        + float(weights["lambda_tgrad"]) * tgrad
        + float(weights["lambda_hgrad"]) * hgrad
        + float(weights.get("lambda_res", 0.0)) * res
        + float(weights.get("lambda_res_z", 0.0)) * res_z
    )
    return total, {"l1": l1, "mse": mse, "cons": cons, "tgrad": tgrad, "hgrad": hgrad, "res": res, "res_z": res_z}


def mlp_baseline_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    weights: dict | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    weights = weights or {"type": "masked_l1"}
    loss_type = weights.get("type", "masked_l1")
    l1 = masked_l1(pred, target, mask)
    if loss_type in ("masked_l1", "l1"):
        return l1, {"l1": l1}
    if loss_type != "shape_aware":
        raise ValueError(f"Unsupported mlp_loss.type: {loss_type}")

    fluct = masked_fluctuation_l1(pred, target, mask)
    tgrad = masked_time_gradient_l1(pred, target, mask)
    shear_heights = weights.get("shear_heights")
    shear = pred.new_tensor(0.0)
    if shear_heights is not None:
        shear = masked_vertical_shear_l1(pred, target, mask, shear_heights)
    total = (
        float(weights.get("lambda_l1", 1.0)) * l1
        + float(weights.get("lambda_fluct", 0.5)) * fluct
        + float(weights.get("lambda_tgrad", 0.2)) * tgrad
        + float(weights.get("lambda_shear", 0.0)) * shear
    )
    return total, {"l1": l1, "fluct": fluct, "tgrad": tgrad, "shear": shear}


def discriminator_loss(real_logits: torch.Tensor, fake_logits: torch.Tensor) -> torch.Tensor:
    return F.binary_cross_entropy_with_logits(real_logits, torch.ones_like(real_logits)) + F.binary_cross_entropy_with_logits(
        fake_logits, torch.zeros_like(fake_logits)
    )


def adversarial_generator_loss(fake_logits: torch.Tensor) -> torch.Tensor:
    return F.binary_cross_entropy_with_logits(fake_logits, torch.ones_like(fake_logits))
