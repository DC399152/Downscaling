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
from src.models import ContextWindGenerator, MLPBaseline, TemporalResidualUNetGenerator  # noqa: E402
from src.utils import (  # noqa: E402
    configure_dataset_paths,
    configure_run_paths,
    copy_config_file,
    ensure_dirs,
    get_device,
    get_git_commit,
    load_config,
    safe_torch_load,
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


def _mlp_kwargs(config: dict) -> dict:
    mlp_cfg = dict(config["mlp_baseline"])
    for key in ("model_type", "lr", "epochs", "patience", "checkpoint", "freeze"):
        mlp_cfg.pop(key, None)
    return mlp_cfg


def load_frozen_mlp(config: dict, device: torch.device) -> MLPBaseline:
    checkpoint = config["mlp_baseline"]["checkpoint"]
    mlp = MLPBaseline(**_mlp_kwargs(config)).to(device)
    ckpt = safe_torch_load(checkpoint, device)
    state = ckpt.get("model") or ckpt
    mlp.load_state_dict(state)
    mlp.eval()
    if bool(config["mlp_baseline"].get("freeze", True)):
        for param in mlp.parameters():
            param.requires_grad = False
    return mlp


def build_generator(config: dict, device: torch.device) -> torch.nn.Module:
    model_cfg = dict(config["model"])
    generator_type = model_cfg.pop("generator_type", "context")
    if generator_type in ("context", "context_wind_generator", "mlp_residual"):
        return ContextWindGenerator(**model_cfg).to(device)
    if generator_type in ("temporal_resunet", "temporal_residual_unet"):
        return TemporalResidualUNetGenerator(**model_cfg).to(device)
    raise ValueError(f"Unsupported model.generator_type: {generator_type}")


def make_generator_input(x: torch.Tensor, coarse: torch.Tensor, config: dict) -> torch.Tensor:
    input_mode = config.get("refiner", {}).get("input_mode", "x_only")
    if input_mode == "x_only":
        return x
    if input_mode == "concat_x_coarse":
        if x.shape[2:] != coarse.shape[2:]:
            raise ValueError(
                "concat_x_coarse requires x and coarse to share [H,T]. "
                f"Got x={tuple(x.shape)} coarse={tuple(coarse.shape)}."
            )
        return torch.cat([x, coarse], dim=1)
    raise ValueError(f"Unsupported refiner.input_mode: {input_mode}")


def loss_config(config: dict) -> dict | None:
    cfg = config.get("mlp_loss")
    if cfg is None:
        return None
    cfg = dict(cfg)
    cfg.setdefault("shear_heights", config["data"]["selected_heights"])
    return cfg


def run_epoch(
    mlp: MLPBaseline,
    generator: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    config: dict,
    train: bool,
) -> dict[str, float]:
    mlp.eval()
    generator.train(train)
    totals: dict[str, float] = {"residual_abs": 0.0}
    n = 0
    for batch in tqdm(loader, leave=False):
        x = batch["x"].to(device)
        y = batch["y"].to(device)
        mask = batch["mask"].to(device)
        with torch.no_grad():
            coarse = mlp(x)
        with torch.set_grad_enabled(train):
            generator_input = make_generator_input(x, coarse, config)
            pred, residual = generator(generator_input, coarse)
            loss, components = mlp_baseline_loss(pred, y, mask, loss_config(config))
            if train:
                assert optimizer is not None
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        bs = x.shape[0]
        totals["loss"] = totals.get("loss", 0.0) + float(loss.detach()) * bs
        for key, value in components.items():
            totals[key] = totals.get(key, 0.0) + float(value.detach()) * bs
        totals["residual_abs"] += float(residual.detach().abs().mean()) * bs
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
        "run_type": "mlp_residual_generator",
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
        "model": config["model"],
        "refiner": config.get("refiner", {"input_mode": "x_only"}),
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
    mlp = load_frozen_mlp(config, device)
    generator = build_generator(config, device)
    optimizer = torch.optim.AdamW(
        generator.parameters(),
        lr=float(config["train"]["lr_g"]),
        weight_decay=float(config["train"]["weight_decay"]),
    )

    best = float("inf")
    patience = int(config["train"]["patience"])
    stale = 0
    history = {"train": [], "val": []}
    ckpt_dir = Path(config["paths"]["checkpoint_dir"])
    for epoch in range(1, int(config["train"]["epochs_pretrain"]) + 1):
        train_metrics = run_epoch(mlp, generator, train_loader, optimizer, device, config, True)
        val_metrics = run_epoch(mlp, generator, val_loader, None, device, config, False)
        history["train"].append(train_metrics)
        history["val"].append(val_metrics)
        latest = {
            "generator": generator.state_dict(),
            "mlp_checkpoint": config["mlp_baseline"]["checkpoint"],
            "config": config,
            "epoch": epoch,
            "val_loss": val_metrics["loss"],
        }
        torch.save(latest, ckpt_dir / "latest_mlp_residual_generator.pt")
        if val_metrics["loss"] < best:
            best = val_metrics["loss"]
            stale = 0
            torch.save(latest, ckpt_dir / "best_mlp_residual_generator.pt")
        else:
            stale += 1
        print(
            f"epoch={epoch} train_loss={train_metrics['loss']:.5f} "
            f"val_loss={val_metrics['loss']:.5f} val_residual_abs={val_metrics['residual_abs']:.5f}"
        )
        if stale >= patience:
            break

    save_json(history, Path(config["paths"]["metrics_dir"]) / "mlp_residual_generator_history.json")
    plot_loss_curves(history, Path(config["paths"]["figure_dir"]) / "mlp_residual_generator_loss.png")
    run_manifest["finished_at_utc"] = utc_now_iso()
    run_manifest["best_val_loss"] = best
    run_manifest["epochs_completed"] = len(history["train"])
    save_json(run_manifest, run_dir / "run_manifest.json")


if __name__ == "__main__":
    main()
