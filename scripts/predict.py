from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.dataset import WindContextDataset  # noqa: E402
from src.metrics import denormalize_y  # noqa: E402
from src.models import ContextWindGenerator  # noqa: E402
from src.utils import get_device, load_config, safe_torch_load  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--sample", required=True, help="Path to a .pt sample file.")
    parser.add_argument("--output", default="outputs/prediction.pt")
    args = parser.parse_args()

    config = load_config(args.config)
    device = get_device(config["train"]["device"])
    split_tmp = Path("outputs/logs/_predict_one.txt")
    split_tmp.parent.mkdir(parents=True, exist_ok=True)
    split_tmp.write_text(str(args.sample) + "\n", encoding="utf-8")
    dataset = WindContextDataset(
        split_tmp,
        config["normalization"]["stats_path"],
        config["baseline"]["mode"],
        config["normalization"]["norm_method"],
        config["data"]["missing_value"],
    )
    batch = dataset[0]
    model = ContextWindGenerator(**config["model"]).to(device)
    ckpt = safe_torch_load(args.checkpoint, device)
    model.load_state_dict(ckpt.get("generator") or ckpt.get("model") or ckpt)
    model.eval()
    stats = safe_torch_load(config["normalization"]["stats_path"])
    with torch.no_grad():
        x = batch["x"].unsqueeze(0).to(device)
        baseline = batch["baseline"].unsqueeze(0).to(device)
        pred, residual = model(x, baseline)
    output = {
        "prediction": denormalize_y(pred.cpu(), stats, config["normalization"]["norm_method"])[0],
        "residual_normalized": residual.cpu()[0],
        "center_time": batch["center_time"],
        "station_id": batch["station_id"],
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    torch.save(output, args.output)
    print(f"Saved prediction to {args.output}")


if __name__ == "__main__":
    main()
