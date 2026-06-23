from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_loss_curves(history: dict, output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7, 4))
    if history.get("train"):
        train_key = "loss" if "loss" in history["train"][0] else "loss_g"
        plt.plot([x[train_key] for x in history["train"]], label=f"train {train_key}")
    if history.get("val"):
        plt.plot([x["loss"] for x in history["val"]], label="val loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def _heatmap(ax, data: np.ndarray, title: str, cmap: str = "viridis") -> None:
    im = ax.imshow(data, aspect="auto", origin="lower", cmap=cmap)
    ax.set_title(title)
    ax.set_xlabel("target step")
    ax.set_ylabel("height index")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


def plot_sample_comparison(
    truth: np.ndarray,
    pred: np.ndarray,
    repeat: np.ndarray,
    linear: np.ndarray,
    output_dir: str | Path,
    prefix: str = "sample",
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    names = ["U", "V"]
    for channel, name in enumerate(names):
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
        _heatmap(axes[0], truth[channel], f"{name} truth")
        _heatmap(axes[1], pred[channel], f"{name} prediction")
        _heatmap(axes[2], pred[channel] - truth[channel], f"{name} error", "coolwarm")
        fig.tight_layout()
        fig.savefig(output_dir / f"{prefix}_{name.lower()}_heatmap.png", dpi=160)
        plt.close(fig)

    speed_truth = np.sqrt(truth[0] ** 2 + truth[1] ** 2)
    speed_pred = np.sqrt(pred[0] ** 2 + pred[1] ** 2)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    _heatmap(axes[0], speed_truth, "speed truth")
    _heatmap(axes[1], speed_pred, "speed prediction")
    _heatmap(axes[2], speed_pred - speed_truth, "speed error", "coolwarm")
    fig.tight_layout()
    fig.savefig(output_dir / f"{prefix}_speed_heatmap.png", dpi=160)
    plt.close(fig)

    h_idx = min(2, truth.shape[1] - 1)
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.plot(truth[0, h_idx], label="real U")
    ax.plot(pred[0, h_idx], label="pred U")
    ax.plot(repeat[0, h_idx], label="repeat U", linestyle="--")
    ax.plot(linear[0, h_idx], label="linear U", linestyle=":")
    ax.set_xlabel("target step")
    ax.set_ylabel("wind component")
    ax.legend(ncol=2)
    fig.tight_layout()
    fig.savefig(output_dir / f"{prefix}_height_timeseries.png", dpi=160)
    plt.close(fig)

    t_idx = min(2, truth.shape[-1] - 1)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(truth[0, :, t_idx], np.arange(truth.shape[1]), label="real U")
    ax.plot(pred[0, :, t_idx], np.arange(pred.shape[1]), label="pred U")
    ax.plot(truth[1, :, t_idx], np.arange(truth.shape[1]), label="real V")
    ax.plot(pred[1, :, t_idx], np.arange(pred.shape[1]), label="pred V")
    ax.set_xlabel("wind component")
    ax.set_ylabel("height index")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / f"{prefix}_vertical_profile.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2))
    _heatmap(axes[0], repeat[0], "repeat U")
    _heatmap(axes[1], linear[0], "linear U")
    _heatmap(axes[2], pred[0], "prediction U")
    _heatmap(axes[3], truth[0], "real U")
    fig.tight_layout()
    fig.savefig(output_dir / f"{prefix}_baseline_prediction_real.png", dpi=160)
    plt.close(fig)
