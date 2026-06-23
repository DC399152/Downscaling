from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.dataset import WindContextDataset  # noqa: E402
from src.losses import adversarial_generator_loss, discriminator_loss, generator_pretrain_loss  # noqa: E402
from src.models import ContextWindGenerator, WindProfileDiscriminator  # noqa: E402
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
    return DataLoader(ds, batch_size=int(config["train"]["batch_size"]), shuffle=shuffle, num_workers=int(config["train"]["num_workers"]))


def validate(generator, loader, device, config) -> float:
    generator.eval()
    total = 0.0
    n = 0
    with torch.no_grad():
        for batch in loader:
            x = batch["x"].to(device)
            y = batch["y"].to(device)
            mask = batch["mask"].to(device)
            x_y_space = batch["x_y_space"].to(device)
            x_valid_mask = batch["x_valid_mask"].to(device)
            baseline = batch["baseline"].to(device)
            pred, residual = generator(x, baseline)
            loss, _ = generator_pretrain_loss(
                pred,
                y,
                x_y_space,
                mask,
                config["loss"],
                x_valid_mask,
                residual,
                baseline,
            )
            total += float(loss) * x.shape[0]
            n += x.shape[0]
    return total / max(n, 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--pretrained", required=True)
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
        "run_type": "gan",
        "dataset_id": args.dataset_id or config.get("dataset_id"),
        "created_at_utc": utc_now_iso(),
        "git_commit": get_git_commit(),
        "config_path": str(args.config),
        "command": " ".join(sys.argv),
        "pretrained": args.pretrained,
        "paths": {
            "split_dir": config["paths"]["split_dir"],
            "stats_path": config["normalization"]["stats_path"],
            "checkpoint_dir": config["paths"]["checkpoint_dir"],
            "metrics_dir": config["paths"]["metrics_dir"],
            "figure_dir": config["paths"]["figure_dir"],
        },
        "model": config["model"],
        "discriminator": config["discriminator"],
        "baseline": config["baseline"],
        "loss": config["loss"],
        "train": config["train"],
    }
    snapshot_config(config, run_dir)
    copy_config_file(args.config, run_dir)
    (run_dir / "dataset_id.txt").write_text(str(run_manifest["dataset_id"] or "unknown") + "\n", encoding="utf-8")
    save_json(run_manifest, run_dir / "run_manifest.json")
    write_notes(run_dir / "notes.md", f"Run {run_manifest['run_id']}")

    train_loader = make_loader(config, "train", True)
    val_loader = make_loader(config, "val", False)
    generator = ContextWindGenerator(**config["model"]).to(device)
    pretrained = safe_torch_load(args.pretrained, device)
    generator.load_state_dict(pretrained.get("model", pretrained))
    discriminator = WindProfileDiscriminator(
        base_channels=int(config["discriminator"]["base_channels"]),
        context_hours=int(config["model"]["context_hours"]),
        norm_type=config["model"]["norm_type"],
        noise_std=float(config["discriminator"]["noise_std"]),
        context_alignment=config["data"].get("context_alignment", "centered"),
    ).to(device)
    opt_g = torch.optim.AdamW(generator.parameters(), lr=float(config["train"]["lr_g"]), weight_decay=float(config["train"]["weight_decay"]))
    opt_d = torch.optim.AdamW(discriminator.parameters(), lr=float(config["train"]["lr_d"]), weight_decay=float(config["train"]["weight_decay"]))

    history = {"train": [], "val": []}
    best = float("inf")
    patience = int(config["train"]["patience"])
    stale = 0
    ckpt_dir = Path(config["paths"]["checkpoint_dir"])
    for epoch in range(1, int(config["train"]["epochs_gan"]) + 1):
        generator.train()
        discriminator.train()
        totals = {"loss_g": 0.0, "loss_d": 0.0, "adv": 0.0, "pre": 0.0}
        n = 0
        for batch in tqdm(train_loader, leave=False):
            x = batch["x"].to(device)
            y = batch["y"].to(device)
            mask = batch["mask"].to(device)
            x_y_space = batch["x_y_space"].to(device)
            x_valid_mask = batch["x_valid_mask"].to(device)
            baseline = batch["baseline"].to(device)

            with torch.no_grad():
                fake, _ = generator(x, baseline)
            real_logits = discriminator(x, y)
            fake_logits = discriminator(x, fake.detach())
            loss_d = discriminator_loss(real_logits, fake_logits)
            opt_d.zero_grad(set_to_none=True)
            loss_d.backward()
            torch.nn.utils.clip_grad_norm_(discriminator.parameters(), float(config["train"]["grad_clip"]))
            opt_d.step()

            fake, residual = generator(x, baseline)
            fake_logits = discriminator(x, fake)
            pre_loss, _ = generator_pretrain_loss(
                fake,
                y,
                x_y_space,
                mask,
                config["loss"],
                x_valid_mask,
                residual,
                baseline,
            )
            adv = adversarial_generator_loss(fake_logits)
            loss_g = pre_loss + float(config["loss"]["lambda_adv"]) * adv
            opt_g.zero_grad(set_to_none=True)
            loss_g.backward()
            torch.nn.utils.clip_grad_norm_(generator.parameters(), float(config["train"]["grad_clip"]))
            opt_g.step()

            bs = x.shape[0]
            totals["loss_g"] += float(loss_g.detach()) * bs
            totals["loss_d"] += float(loss_d.detach()) * bs
            totals["adv"] += float(adv.detach()) * bs
            totals["pre"] += float(pre_loss.detach()) * bs
            n += bs

        train_metrics = {k: v / max(n, 1) for k, v in totals.items()}
        val_loss = validate(generator, val_loader, device, config)
        history["train"].append(train_metrics)
        history["val"].append({"loss": val_loss})
        ckpt = {
            "generator": generator.state_dict(),
            "discriminator": discriminator.state_dict(),
            "config": config,
            "epoch": epoch,
            "val_loss": val_loss,
        }
        torch.save(ckpt, ckpt_dir / "latest_gan.pt")
        if val_loss < best:
            best = val_loss
            stale = 0
            torch.save(ckpt, ckpt_dir / "best_gan.pt")
        else:
            stale += 1
        print(f"epoch={epoch} loss_g={train_metrics['loss_g']:.5f} loss_d={train_metrics['loss_d']:.5f} val_loss={val_loss:.5f}")
        if stale >= patience:
            print(f"Early stopping at epoch {epoch} after {patience} epochs without validation improvement.")
            break

    save_json(history, Path(config["paths"]["metrics_dir"]) / "gan_history.json")
    plot_loss_curves(history, Path(config["paths"]["figure_dir"]) / "gan_loss.png")
    run_manifest["finished_at_utc"] = utc_now_iso()
    run_manifest["best_val_loss"] = best
    run_manifest["epochs_completed"] = len(history["train"])
    save_json(run_manifest, run_dir / "run_manifest.json")


if __name__ == "__main__":
    main()
