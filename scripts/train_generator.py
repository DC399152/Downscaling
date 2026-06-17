from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.dataset import WindContextDataset  # noqa: E402
from src.losses import generator_pretrain_loss  # noqa: E402
from src.models import ContextWindGenerator  # noqa: E402
from src.utils import ensure_dirs, get_device, load_config, save_json, set_seed  # noqa: E402
from src.visualize import plot_loss_curves  # noqa: E402


def make_loader(config: dict, split: str, shuffle: bool) -> DataLoader:
    ds = WindContextDataset(
        Path(config["paths"]["split_dir"]) / f"{split}.txt",
        config["normalization"]["stats_path"],
        config["baseline"]["mode"],
        config["normalization"]["norm_method"],
        config["data"]["missing_value"],
    )
    return DataLoader(
        ds,
        batch_size=int(config["train"]["batch_size"]),
        shuffle=shuffle,
        num_workers=int(config["train"]["num_workers"]),
        pin_memory=True,
    )


def run_epoch(model, loader, optimizer, device, config, train: bool) -> dict[str, float]:
    model.train(train)
    totals = {"loss": 0.0, "l1": 0.0, "mse": 0.0, "cons": 0.0, "tgrad": 0.0, "hgrad": 0.0}
    n = 0
    for batch in tqdm(loader, leave=False):
        x = batch["x"].to(device)
        y = batch["y"].to(device)
        mask = batch["mask"].to(device)
        x_y_space = batch["x_y_space"].to(device)
        x_valid_mask = batch["x_valid_mask"].to(device)
        baseline = batch["baseline"].to(device)
        with torch.set_grad_enabled(train):
            pred, _ = model(x, baseline)
            loss, parts = generator_pretrain_loss(
                pred,
                y,
                x_y_space,
                mask,
                config["loss"],
                x_valid_mask,
            )
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(config["train"]["grad_clip"]))
                optimizer.step()
        bs = x.shape[0]
        totals["loss"] += float(loss.detach()) * bs
        for key, value in parts.items():
            totals[key] += float(value.detach()) * bs
        n += bs
    return {key: value / max(n, 1) for key, value in totals.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    set_seed(int(config["seed"]))
    ensure_dirs(config)
    device = get_device(config["train"]["device"])

    train_loader = make_loader(config, "train", True)
    val_loader = make_loader(config, "val", False)
    model = ContextWindGenerator(**config["model"]).to(device)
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


if __name__ == "__main__":
    main()
