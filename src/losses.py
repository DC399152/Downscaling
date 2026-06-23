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


def masked_height_gradient_l1(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if pred.shape[-2] < 2:
        return pred.new_tensor(0.0)
    grad_pred = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    grad_target = target[:, :, 1:, :] - target[:, :, :-1, :]
    grad_mask = mask[:, :, 1:, :] & mask[:, :, :-1, :]
    return masked_l1(grad_pred, grad_target, grad_mask)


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


def discriminator_loss(real_logits: torch.Tensor, fake_logits: torch.Tensor) -> torch.Tensor:
    return F.binary_cross_entropy_with_logits(real_logits, torch.ones_like(real_logits)) + F.binary_cross_entropy_with_logits(
        fake_logits, torch.zeros_like(fake_logits)
    )


def adversarial_generator_loss(fake_logits: torch.Tensor) -> torch.Tensor:
    return F.binary_cross_entropy_with_logits(fake_logits, torch.ones_like(fake_logits))
