from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.dataset import WindContextDataset  # noqa: E402
from src.losses import mlp_baseline_loss  # noqa: E402
from src.models import (  # noqa: E402
    ERA5FusionMLPBaseline,
    HeightAttentionMLPBaseline,
    HeightConvMLPBaseline,
    MLPBaseline,
    TimeEmbeddingMLPBaseline,
)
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
        bool(config.get("auxiliary", {}).get("use_era5", False)),
    )
    return DataLoader(
        ds,
        batch_size=int(config["train"]["batch_size"]),
        shuffle=shuffle,
        num_workers=int(config["train"]["num_workers"]),
        pin_memory=True,
    )


def build_model(config: dict, device: torch.device) -> torch.nn.Module:
    mlp_cfg = dict(config["mlp_baseline"])
    model_type = mlp_cfg.pop("model_type", "plain")
    for key in ("lr", "epochs", "patience"):
        mlp_cfg.pop(key, None)
    if model_type == "plain":
        return MLPBaseline(**mlp_cfg).to(device)
    if model_type == "height_attention":
        return HeightAttentionMLPBaseline(**mlp_cfg).to(device)
    if model_type == "height_conv":
        return HeightConvMLPBaseline(**mlp_cfg).to(device)
    if model_type == "time_embedding":
        return TimeEmbeddingMLPBaseline(**mlp_cfg).to(device)
    if model_type == "era5_fusion":
        return ERA5FusionMLPBaseline(**mlp_cfg).to(device)
    raise ValueError(f"Unsupported mlp_baseline.model_type: {model_type}")


def run_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    train: bool,
    loss_cfg: dict | None = None,
) -> dict[str, float]:
    model.train(train)
    totals: dict[str, float] = {}
    n = 0
    for batch in tqdm(loader, leave=False):
        x = batch["x"].to(device)
        y = batch["y"].to(device)
        mask = batch["mask"].to(device)
        era5 = batch.get("era5")
        if era5 is not None:
            era5 = era5.to(device)
        with torch.set_grad_enabled(train):
            pred = model(x, era5) if era5 is not None else model(x)
            loss, components = mlp_baseline_loss(pred, y, mask, loss_cfg)
            if train:
                assert optimizer is not None
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        bs = x.shape[0]
        totals["loss"] = totals.get("loss", 0.0) + float(loss.detach()) * bs
        for key, value in components.items():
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
    set_seed(int(config["seed"]))
    ensure_dirs(config)
    device = get_device(config["train"]["device"])

    run_dir = Path(config["paths"]["output_dir"]) if args.run_id else Path(config["paths"]["checkpoint_dir"]).parent
    run_manifest = {
        "run_id": args.run_id or config.get("run_id") or run_dir.name,
        "run_type": "mlp_baseline",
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
        "mlp_baseline": config["mlp_baseline"],
        "dataset": config.get("dataset", {}),
        "loss": config.get("mlp_loss", {"type": "masked_l1"}),
        "train": config["train"],
    }
    snapshot_config(config, run_dir)
    copy_config_file(args.config, run_dir)
    (run_dir / "dataset_id.txt").write_text(str(run_manifest["dataset_id"] or "unknown") + "\n", encoding="utf-8")
    save_json(run_manifest, run_dir / "run_manifest.json")
    write_notes(run_dir / "notes.md", f"Run {run_manifest['run_id']}")

    train_loader = make_loader(config, "train", True)
    val_loader = make_loader(config, "val", False)
    model = build_model(config, device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["mlp_baseline"].get("lr", config["train"]["lr_g"])),
        weight_decay=float(config["train"]["weight_decay"]),
    )

    best = float("inf")
    patience = int(config["mlp_baseline"].get("patience", config["train"]["patience"]))
    epochs = int(config["mlp_baseline"].get("epochs", config["train"]["epochs_pretrain"]))
    stale = 0
    history = {"train": [], "val": []}
    ckpt_dir = Path(config["paths"]["checkpoint_dir"])

    for epoch in range(1, epochs + 1):
        train_metrics = run_epoch(model, train_loader, optimizer, device, True, config.get("mlp_loss"))
        val_metrics = run_epoch(model, val_loader, None, device, False, config.get("mlp_loss"))
        history["train"].append(train_metrics)
        history["val"].append(val_metrics)
        latest = {
            "model": model.state_dict(),
            "config": config,
            "epoch": epoch,
            "val_loss": val_metrics["loss"],
        }
        torch.save(latest, ckpt_dir / "latest_mlp_baseline.pt")
        if val_metrics["loss"] < best:
            best = val_metrics["loss"]
            stale = 0
            torch.save(latest, ckpt_dir / "best_mlp_baseline.pt")
        else:
            stale += 1
        print(f"epoch={epoch} train_loss={train_metrics['loss']:.5f} val_loss={val_metrics['loss']:.5f}")
        if stale >= patience:
            break

    save_json(history, Path(config["paths"]["metrics_dir"]) / "mlp_baseline_history.json")
    plot_loss_curves(history, Path(config["paths"]["figure_dir"]) / "mlp_baseline_loss.png")
    run_manifest["finished_at_utc"] = utc_now_iso()
    run_manifest["best_val_loss"] = best
    run_manifest["epochs_completed"] = len(history["train"])
    save_json(run_manifest, run_dir / "run_manifest.json")


if __name__ == "__main__":
    main()
