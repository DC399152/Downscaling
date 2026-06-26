from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.dataset import WindContextDataset  # noqa: E402
from src.metrics import compute_metrics, denormalize_y  # noqa: E402
from src.models import ContextWindGenerator, MLPBaseline, TemporalResidualUNetGenerator  # noqa: E402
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


def _mlp_kwargs(config: dict) -> dict:
    mlp_cfg = dict(config["mlp_baseline"])
    for key in ("model_type", "lr", "epochs", "patience", "checkpoint", "freeze"):
        mlp_cfg.pop(key, None)
    return mlp_cfg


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


def load_frozen_mlp(config: dict, device: torch.device) -> MLPBaseline:
    mlp = MLPBaseline(**_mlp_kwargs(config)).to(device)
    ckpt = safe_torch_load(config["mlp_baseline"]["checkpoint"], device)
    state = ckpt.get("model") or ckpt
    mlp.load_state_dict(state)
    mlp.eval()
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


def load_generator(checkpoint_path: str, config: dict, device: torch.device) -> torch.nn.Module:
    generator = build_generator(config, device)
    ckpt = safe_torch_load(checkpoint_path, device)
    state = ckpt.get("generator") or ckpt.get("model") or ckpt
    generator.load_state_dict(state)
    generator.eval()
    return generator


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
    )
    loader = DataLoader(dataset, batch_size=int(config["train"]["batch_size"]), shuffle=False, num_workers=0)
    mlp = load_frozen_mlp(config, device)
    generator = load_generator(args.checkpoint, config, device)

    all_y, all_mask, all_repeat_ref = [], [], []
    preds = {"repeat_baseline": [], "mlp_baseline": [], "mlp_residual_generator": []}
    first_plot = None
    with torch.no_grad():
        for batch in loader:
            x = batch["x"].to(device)
            y = batch["y"].to(device)
            mask = batch["mask"].to(device)
            coarse = mlp(x)
            generator_input = make_generator_input(x, coarse, config)
            pred, _ = generator(generator_input, coarse)

            y_den = denormalize_y(y, stats, config["normalization"]["norm_method"]).cpu()
            repeat_den = denormalize_y(batch["baseline_repeat"].to(device), stats, config["normalization"]["norm_method"]).cpu()
            coarse_den = denormalize_y(coarse, stats, config["normalization"]["norm_method"]).cpu()
            pred_den = denormalize_y(pred, stats, config["normalization"]["norm_method"]).cpu()
            mask_cpu = mask.cpu()
            all_y.append(y_den)
            all_mask.append(mask_cpu)
            all_repeat_ref.append(repeat_den)
            preds["repeat_baseline"].append(repeat_den)
            preds["mlp_baseline"].append(coarse_den)
            preds["mlp_residual_generator"].append(pred_den)
            if first_plot is None and y_den.shape[0] > 0:
                first_plot = (y_den[0], pred_den[0], repeat_den[0])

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
        "mlp_checkpoint": config["mlp_baseline"]["checkpoint"],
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
        "model": f"Frozen MLPBaseline + {config['model'].get('generator_type', 'context')} residual",
    }
    save_json(eval_manifest, metrics_dir / f"{named_metrics}_manifest.json")
    print(results)

    if first_plot is not None:
        truth, pred, repeat = [x.numpy() for x in first_plot]
        plot_sample_comparison(truth, pred, repeat, config["paths"]["figure_dir"], prefix=args.split)


if __name__ == "__main__":
    main()
