from __future__ import annotations

import json
import random
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import yaml


def load_config(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dirs(config: Dict[str, Any]) -> None:
    for value in config.get("paths", {}).values():
        if isinstance(value, str) and not value.endswith((".txt", ".pt", ".yaml")):
            Path(value).mkdir(parents=True, exist_ok=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def get_device(requested: str) -> torch.device:
    if requested == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(requested)


def save_json(data: Dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def save_yaml(data: Dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def get_git_commit() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()
    except Exception:
        return "unknown"


def configure_dataset_paths(config: Dict[str, Any], dataset_id: str | None) -> Dict[str, Any]:
    if not dataset_id:
        return config
    root = f"./data/datasets/{dataset_id}"
    config["dataset_id"] = dataset_id
    config.setdefault("paths", {})
    config["paths"]["processed_dir"] = root
    config["paths"]["samples_dir"] = f"{root}/samples"
    config["paths"]["split_dir"] = f"{root}/splits"
    config.setdefault("normalization", {})
    config["normalization"]["stats_path"] = f"{root}/norm_stats.pt"
    return config


def configure_run_paths(config: Dict[str, Any], run_id: str | None) -> Dict[str, Any]:
    if not run_id:
        return config
    root = f"./outputs/runs/{run_id}"
    config["run_id"] = run_id
    config.setdefault("paths", {})
    config["paths"]["output_dir"] = root
    config["paths"]["checkpoint_dir"] = f"{root}/checkpoints"
    config["paths"]["figure_dir"] = f"{root}/figures"
    config["paths"]["metrics_dir"] = f"{root}/metrics"
    config["paths"]["log_dir"] = f"{root}/logs"
    return config


def snapshot_config(config: Dict[str, Any], destination_dir: str | Path) -> None:
    destination = Path(destination_dir)
    destination.mkdir(parents=True, exist_ok=True)
    save_yaml(config, destination / "config_used.yaml")
    (destination / "git_commit.txt").write_text(get_git_commit() + "\n", encoding="utf-8")


def write_notes(path: str | Path, title: str) -> None:
    path = Path(path)
    if not path.exists():
        path.write_text(f"# {title}\n\n", encoding="utf-8")


def copy_config_file(config_path: str | Path, destination_dir: str | Path) -> None:
    source = Path(config_path)
    if source.exists():
        destination = Path(destination_dir)
        destination.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination / source.name)


def read_split(path: str | Path) -> list[str]:
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def safe_torch_load(path: str | Path, map_location: str | torch.device = "cpu") -> Any:
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)
