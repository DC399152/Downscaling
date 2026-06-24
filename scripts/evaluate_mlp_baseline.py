from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.dataset import WindContextDataset  # noqa: E402
from src.metrics import compute_metrics, denormalize_y  # noqa: E402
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
    get_device,
    get_git_commit,
    load_config,
    safe_torch_load,
    save_json,
    snapshot_config,
    utc_now_iso,
    write_notes,
)
from src.visualize import plot_sample_comparison  # noqa: E402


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


def load_mlp(checkpoint_path: str, config: dict, device: torch.device) -> torch.nn.Module:
    model = build_model(config, device)
    ckpt = safe_torch_load(checkpoint_path, device)
    state = ckpt.get("model") or ckpt
    model.load_state_dict(state)
    model.eval()
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--dataset-id", default=None, help="Read splits/stats from data/datasets/<dataset-id>.")
    parser.add_argument("--run-id", default=None, help="Write evaluation outputs under outputs/runs/<run-id>.")
    parser.add_argument("--metrics-name", default=None, help="Optional metrics filename without .json.")
    args = parser.parse_args()

    config = load_config(args.config)
    configure_dataset_paths(config, args.dataset_id)
    configure_run_paths(config, args.run_id)
    device = get_device(config["train"]["device"])
    stats = safe_torch_load(config["normalization"]["stats_path"])
    run_dir = Path(config["paths"]["output_dir"]) if args.run_id else Path(config["paths"]["metrics_dir"]).parent
    if args.run_id:
        snapshot_config(config, run_dir)
        copy_config_file(args.config, run_dir)
        write_notes(run_dir / "notes.md", f"Run {args.run_id}")

    dataset = WindContextDataset(
        Path(config["paths"]["split_dir"]) / f"{args.split}.txt",
        config["normalization"]["stats_path"],
        config["baseline"]["mode"],
        config["normalization"]["norm_method"],
        config["data"]["missing_value"],
        bool(config.get("dataset", {}).get("use_mask_channels", True)),
        bool(config.get("auxiliary", {}).get("use_era5", False)),
    )
    loader = DataLoader(dataset, batch_size=int(config["train"]["batch_size"]), shuffle=False, num_workers=0)
    model = load_mlp(args.checkpoint, config, device)

    all_y, all_mask, all_repeat_ref = [], [], []
    preds = {"repeat_baseline": [], "linear_baseline": [], "mlp_baseline": []}
    first_plot = None
    with torch.no_grad():
        for batch in loader:
            x = batch["x"].to(device)
            y = batch["y"].to(device)
            mask = batch["mask"].to(device)
            era5 = batch.get("era5")
            if era5 is not None:
                era5 = era5.to(device)
            pred = model(x, era5) if era5 is not None else model(x)

            y_den = denormalize_y(y, stats, config["normalization"]["norm_method"]).cpu()
            repeat_den = denormalize_y(batch["baseline_repeat"].to(device), stats, config["normalization"]["norm_method"]).cpu()
            linear_den = denormalize_y(batch["baseline_linear"].to(device), stats, config["normalization"]["norm_method"]).cpu()
            pred_den = denormalize_y(pred, stats, config["normalization"]["norm_method"]).cpu()
            mask_cpu = mask.cpu()
            all_y.append(y_den)
            all_mask.append(mask_cpu)
            all_repeat_ref.append(repeat_den)
            preds["repeat_baseline"].append(repeat_den)
            preds["linear_baseline"].append(linear_den)
            preds["mlp_baseline"].append(pred_den)
            if first_plot is None and y_den.shape[0] > 0:
                first_plot = (y_den[0], pred_den[0], repeat_den[0], linear_den[0])

    target = torch.cat(all_y, dim=0)
    mask = torch.cat(all_mask, dim=0)
    repeat_ref = torch.cat(all_repeat_ref, dim=0)
    results = {}
    for name, chunks in preds.items():
        results[name] = compute_metrics(torch.cat(chunks, dim=0), target, mask, baseline=repeat_ref)

    metrics_dir = Path(config["paths"]["metrics_dir"])
    checkpoint_stem = Path(args.checkpoint).stem
    named_metrics = args.metrics_name or f"{args.split}_metrics_{checkpoint_stem}"
    save_json(results, metrics_dir / f"{args.split}_metrics.json")
    save_json(results, metrics_dir / f"{named_metrics}.json")
    eval_manifest = {
        "created_at_utc": utc_now_iso(),
        "git_commit": get_git_commit(),
        "config_path": str(args.config),
        "checkpoint": args.checkpoint,
        "split": args.split,
        "dataset_id": args.dataset_id or config.get("dataset_id"),
        "run_id": args.run_id or config.get("run_id"),
        "metrics_files": [
            str(metrics_dir / f"{args.split}_metrics.json"),
            str(metrics_dir / f"{named_metrics}.json"),
        ],
        "paths": {
            "split_dir": config["paths"]["split_dir"],
            "stats_path": config["normalization"]["stats_path"],
            "metrics_dir": config["paths"]["metrics_dir"],
            "figure_dir": config["paths"]["figure_dir"],
        },
        "model": config["mlp_baseline"].get("model_type", "plain"),
    }
    save_json(eval_manifest, metrics_dir / f"{named_metrics}_manifest.json")
    print(results)

    if first_plot is not None:
        truth, pred, repeat, linear = [x.numpy() for x in first_plot]
        plot_sample_comparison(truth, pred, repeat, linear, config["paths"]["figure_dir"], prefix=args.split)


if __name__ == "__main__":
    main()
