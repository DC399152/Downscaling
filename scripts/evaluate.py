from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.dataset import WindContextDataset  # noqa: E402
from src.metrics import compute_metrics, denormalize_y  # noqa: E402
from src.models import ContextWindGenerator  # noqa: E402
from src.utils import get_device, load_config, safe_torch_load, save_json  # noqa: E402
from src.visualize import plot_sample_comparison  # noqa: E402


def load_generator(checkpoint_path: str, config: dict, device: torch.device) -> ContextWindGenerator:
    model = ContextWindGenerator(**config["model"]).to(device)
    ckpt = safe_torch_load(checkpoint_path, device)
    state = ckpt.get("generator") or ckpt.get("model") or ckpt
    model.load_state_dict(state)
    model.eval()
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    args = parser.parse_args()

    config = load_config(args.config)
    device = get_device(config["train"]["device"])
    stats = safe_torch_load(config["normalization"]["stats_path"])
    dataset = WindContextDataset(
        Path(config["paths"]["split_dir"]) / f"{args.split}.txt",
        config["normalization"]["stats_path"],
        config["baseline"]["mode"],
        config["normalization"]["norm_method"],
        config["data"]["missing_value"],
    )
    loader = DataLoader(dataset, batch_size=int(config["train"]["batch_size"]), shuffle=False, num_workers=0)
    model = load_generator(args.checkpoint, config, device)

    all_y, all_mask = [], []
    preds = {"repeat_baseline": [], "linear_baseline": [], "checkpoint_model": []}
    first_plot = None
    with torch.no_grad():
        for batch in loader:
            x = batch["x"].to(device)
            y = batch["y"].to(device)
            mask = batch["mask"].to(device)
            baseline = batch["baseline"].to(device)
            pred, _ = model(x, baseline)

            y_den = denormalize_y(y, stats, config["normalization"]["norm_method"]).cpu()
            repeat_den = denormalize_y(batch["baseline_repeat"].to(device), stats, config["normalization"]["norm_method"]).cpu()
            linear_den = denormalize_y(batch["baseline_linear"].to(device), stats, config["normalization"]["norm_method"]).cpu()
            pred_den = denormalize_y(pred, stats, config["normalization"]["norm_method"]).cpu()
            mask_cpu = mask.cpu()
            all_y.append(y_den)
            all_mask.append(mask_cpu)
            preds["repeat_baseline"].append(repeat_den)
            preds["linear_baseline"].append(linear_den)
            preds["checkpoint_model"].append(pred_den)
            if first_plot is None and y_den.shape[0] > 0:
                first_plot = (y_den[0], pred_den[0], repeat_den[0], linear_den[0])

    target = torch.cat(all_y, dim=0)
    mask = torch.cat(all_mask, dim=0)
    results = {}
    for name, chunks in preds.items():
        results[name] = compute_metrics(torch.cat(chunks, dim=0), target, mask)
    save_json(results, Path(config["paths"]["metrics_dir"]) / f"{args.split}_metrics.json")
    print(results)

    if first_plot is not None:
        truth, pred, repeat, linear = [x.numpy() for x in first_plot]
        plot_sample_comparison(truth, pred, repeat, linear, config["paths"]["figure_dir"], prefix=args.split)


if __name__ == "__main__":
    main()
