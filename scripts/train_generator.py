from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.dataset import WindContextDataset  # noqa: E402
from src.losses import generator_pretrain_loss, masked_l1, mlp_baseline_loss  # noqa: E402
from src.models import ContextWindGenerator, HeightTimeFactorizedGenerator, TemporalUNetDirectGenerator  # noqa: E402
from src.utils import (  # noqa: E402
    configure_dataset_paths,
    configure_run_paths,
    copy_config_file,
    ensure_dirs,
    get_device,
    get_git_commit,
    load_config,
    save_json,
    set_seed,
    snapshot_config,
    utc_now_iso,
    write_notes,
)
from src.visualize import plot_loss_curves  # noqa: E402


def make_loader(config: dict, split: str, shuffle: bool) -> DataLoader:
    ds = WindContextDataset(
        Path(config["paths"]["split_dir"]) / f"{split}.txt",
        config["normalization"]["stats_path"],
        config["baseline"]["mode"],
        config["normalization"]["norm_method"],
        config["data"]["missing_value"],
        bool(config.get("dataset", {}).get("use_mask_channels", True)),
    )
    return DataLoader(
        ds,
        batch_size=int(config["train"]["batch_size"]),
        shuffle=shuffle,
        num_workers=int(config["train"]["num_workers"]),
        pin_memory=True,
    )


def compute_train_residual_stats(loader: DataLoader) -> tuple[torch.Tensor, torch.Tensor]:
    sums = None
    counts = None
    for batch in tqdm(loader, leave=False, desc="residual stats mean"):
        residual = batch["y"] - batch["baseline"]
        mask = batch["mask"].bool()
        mask_f = mask.to(residual.dtype)
        batch_sum = (residual * mask_f).sum(dim=(0, 2, 3))
        batch_count = mask_f.sum(dim=(0, 2, 3))
        sums = batch_sum if sums is None else sums + batch_sum
        counts = batch_count if counts is None else counts + batch_count
    if sums is None or counts is None:
        raise ValueError("Cannot compute residual stats from an empty training loader.")
    mean = sums / counts.clamp_min(1.0)

    sq_sums = torch.zeros_like(mean)
    for batch in tqdm(loader, leave=False, desc="residual stats std"):
        residual = batch["y"] - batch["baseline"]
        mask = batch["mask"].bool()
        centered = residual - mean.view(1, -1, 1, 1)
        sq_sums += ((centered**2) * mask.to(residual.dtype)).sum(dim=(0, 2, 3))
    std = torch.sqrt(sq_sums / counts.clamp_min(1.0)).clamp_min(1e-6)
    return mean, std


def build_generator(config: dict, device: torch.device) -> torch.nn.Module:
    model_cfg = dict(config["model"])
    generator_type = model_cfg.pop("generator_type", "context")
    if generator_type in ("context", "context_wind_generator", "mlp_residual"):
        return ContextWindGenerator(**model_cfg).to(device)
    if generator_type in ("temporal_unet_direct", "temporal_direct_unet", "direct_temporal_unet"):
        return TemporalUNetDirectGenerator(**model_cfg).to(device)
    if generator_type in ("ht_factornet", "height_time_factornet"):
        return HeightTimeFactorizedGenerator(**model_cfg).to(device)
    raise ValueError(f"Unsupported model.generator_type: {generator_type}")


def uses_direct_shape_loss(config: dict) -> bool:
    return config["model"].get("generator_type") in (
        "temporal_unet_direct",
        "temporal_direct_unet",
        "direct_temporal_unet",
        "ht_factornet",
        "height_time_factornet",
    )


def direct_loss_config(config: dict) -> dict | None:
    cfg = config.get("mlp_loss")
    if cfg is None:
        return None
    cfg = dict(cfg)
    cfg.setdefault("shear_heights", config["data"]["selected_heights"])
    return cfg


def residual_constraint_weight(config: dict) -> float:
    return float(config.get("mlp_loss", {}).get("lambda_residual_constraint", 0.0))


def run_epoch(model, loader, optimizer, device, config, train: bool) -> dict[str, float]:
    model.train(train)
    totals = {"loss": 0.0}
    n = 0
    use_direct_loss = uses_direct_shape_loss(config)
    for batch in tqdm(loader, leave=False):
        x = batch["x"].to(device)
        y = batch["y"].to(device)
        mask = batch["mask"].to(device)
        x_y_space = batch["x_y_space"].to(device)
        x_valid_mask = batch["x_valid_mask"].to(device)
        baseline = batch["baseline"].to(device)
        with torch.set_grad_enabled(train):
            pred, residual = model(x, baseline)
            if use_direct_loss:
                loss, parts = mlp_baseline_loss(pred, y, mask, direct_loss_config(config))
                lambda_res = residual_constraint_weight(config)
                if lambda_res > 0:
                    coarse = pred - residual
                    residual_target = y - coarse
                    residual_constraint = masked_l1(residual, residual_target, mask)
                    loss = loss + lambda_res * residual_constraint
                    parts["residual_constraint"] = residual_constraint
            else:
                loss, parts = generator_pretrain_loss(
                    pred,
                    y,
                    x_y_space,
                    mask,
                    config["loss"],
                    x_valid_mask,
                    residual,
                    baseline,
                    getattr(model, "residual_mean", None),
                    getattr(model, "residual_std", None),
                    getattr(model, "residual_mode", "direct"),
                )
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(config["train"]["grad_clip"]))
                optimizer.step()
        bs = x.shape[0]
        totals["loss"] += float(loss.detach()) * bs
        for key, value in parts.items():
            totals[key] = totals.get(key, 0.0) + float(value.detach()) * bs
        n += bs
    return {key: value / max(n, 1) for key, value in totals.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--dataset-id", default=None, help="Read splits/stats from data/datasets/<dataset-id>.")
    parser.add_argument("--run-id", default=None, help="Write outputs under outputs/runs/<run-id>.")
    args = parser.parse_args()
    config = load_config(args.config)
    configure_dataset_paths(config, args.dataset_id)
    configure_run_paths(config, args.run_id)
    config["loss"]["context_alignment"] = config["data"].get("context_alignment", "centered")
    set_seed(int(config["seed"]))
    ensure_dirs(config)
    device = get_device(config["train"]["device"])
    run_dir = Path(config["paths"]["output_dir"]) if args.run_id else Path(config["paths"]["checkpoint_dir"]).parent
    run_manifest = {
        "run_id": args.run_id or config.get("run_id") or run_dir.name,
        "run_type": "generator",
        "dataset_id": args.dataset_id or config.get("dataset_id"),
        "created_at_utc": utc_now_iso(),
        "git_commit": get_git_commit(),
        "config_path": str(args.config),
        "command": " ".join(sys.argv),
        "paths": {
            "split_dir": config["paths"]["split_dir"],
            "stats_path": config["normalization"]["stats_path"],
            "checkpoint_dir": config["paths"]["checkpoint_dir"],
            "metrics_dir": config["paths"]["metrics_dir"],
            "figure_dir": config["paths"]["figure_dir"],
        },
        "model": config["model"],
        "baseline": config["baseline"],
        "loss": config["loss"],
        "mlp_loss": config.get("mlp_loss"),
        "train": config["train"],
    }
    snapshot_config(config, run_dir)
    copy_config_file(args.config, run_dir)
    (run_dir / "dataset_id.txt").write_text(str(run_manifest["dataset_id"] or "unknown") + "\n", encoding="utf-8")
    save_json(run_manifest, run_dir / "run_manifest.json")
    write_notes(run_dir / "notes.md", f"Run {run_manifest['run_id']}")

    train_loader = make_loader(config, "train", True)
    val_loader = make_loader(config, "val", False)
    model = build_generator(config, device)
    if config["model"].get("residual_mode", "direct") == "z_score":
        residual_mean, residual_std = compute_train_residual_stats(make_loader(config, "train", False))
        model.set_residual_stats(residual_mean.to(device), residual_std.to(device))
        residual_stats = {
            "space": "normalized_y_minus_normalized_baseline",
            "residual_mean": [float(x) for x in residual_mean.tolist()],
            "residual_std": [float(x) for x in residual_std.tolist()],
        }
        save_json(residual_stats, Path(config["paths"]["metrics_dir"]) / "residual_stats.json")
        run_manifest["residual_stats"] = residual_stats
        print(f"residual_mean={residual_stats['residual_mean']} residual_std={residual_stats['residual_std']}")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["train"]["lr_g"]),
        weight_decay=float(config["train"]["weight_decay"]),
    )

    best = float("inf")
    patience = int(config["train"]["patience"])
    stale = 0
    history = {"train": [], "val": []}
    ckpt_dir = Path(config["paths"]["checkpoint_dir"])
    for epoch in range(1, int(config["train"]["epochs_pretrain"]) + 1):
        train_metrics = run_epoch(model, train_loader, optimizer, device, config, True)
        val_metrics = run_epoch(model, val_loader, optimizer, device, config, False)
        history["train"].append(train_metrics)
        history["val"].append(val_metrics)
        latest = {"model": model.state_dict(), "config": config, "epoch": epoch, "val_loss": val_metrics["loss"]}
        torch.save(latest, ckpt_dir / "latest_generator.pt")
        if val_metrics["loss"] < best:
            best = val_metrics["loss"]
            stale = 0
            torch.save(latest, ckpt_dir / "best_generator.pt")
        else:
            stale += 1
        print(f"epoch={epoch} train_loss={train_metrics['loss']:.5f} val_loss={val_metrics['loss']:.5f}")
        if stale >= patience:
            break

    save_json(history, Path(config["paths"]["metrics_dir"]) / "generator_history.json")
    plot_loss_curves(history, Path(config["paths"]["figure_dir"]) / "generator_loss.png")
    run_manifest["finished_at_utc"] = utc_now_iso()
    run_manifest["best_val_loss"] = best
    run_manifest["epochs_completed"] = len(history["train"])
    save_json(run_manifest, run_dir / "run_manifest.json")


if __name__ == "__main__":
    main()
