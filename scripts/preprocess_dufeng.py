from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.preprocessing_nc import SampleRecord, compute_normalization_stats, write_time_splits  # noqa: E402
from src.utils import (  # noqa: E402
    configure_dataset_paths,
    copy_config_file,
    ensure_dirs,
    get_git_commit,
    load_config,
    save_json,
    snapshot_config,
    utc_now_iso,
    write_notes,
)


def _sanitize(value: str) -> str:
    keep = []
    for ch in str(value):
        keep.append(ch if ch.isalnum() or ch in ("-", "_") else "-")
    return "".join(keep).strip("-") or "unknown"


def _time_string(value: pd.Timestamp) -> str:
    return value.strftime("%Y-%m-%dT%H:%M")


def _uv_from_speed_direction(speed: pd.Series, direction_deg: pd.Series) -> tuple[pd.Series, pd.Series]:
    radians = np.deg2rad(direction_deg.astype(float))
    return -speed.astype(float) * np.sin(radians), -speed.astype(float) * np.cos(radians)


def _file_resolution_minutes(path: Path) -> int | None:
    name = path.name.lower()
    if "1min" in name:
        return 1
    if "10min" in name:
        return 10
    try:
        times = pd.read_excel(path, usecols=["time"], nrows=4, engine="openpyxl")["time"]
    except Exception:
        return None
    times = pd.to_datetime(times, errors="coerce").dropna().sort_values()
    if len(times) < 2:
        return None
    deltas = times.diff().dropna().dt.total_seconds() / 60.0
    for resolution in (1, 10):
        if bool((deltas == resolution).any()):
            return resolution
    return None


def read_dufeng_resolution(config: dict[str, Any], resolution_minutes: int) -> tuple[pd.DataFrame, list[str]]:
    data_cfg = config["data"]
    raw_dir = Path(config["paths"]["raw_dir"])
    heights = [int(h) for h in data_cfg["source_column_heights"]]
    candidates = [path for path in raw_dir.rglob("*.xlsx") if not path.name.startswith("~$")]
    files = sorted(path for path in candidates if _file_resolution_minutes(path) == resolution_minutes)
    if not files:
        raise FileNotFoundError(f"No {resolution_minutes}min Excel files found under {raw_dir}")

    required_cols = ["ID_system", "time"]
    for height in heights:
        required_cols.extend([f"WS_{height}_MEAN", f"WD_{height}_MEAN"])

    chunks = []
    for path in files:
        df = pd.read_excel(path, usecols=lambda c: c in required_cols, engine="openpyxl")
        missing = [col for col in required_cols if col not in df.columns]
        if missing:
            raise KeyError(f"{path} is missing columns: {missing}")
        df["time"] = pd.to_datetime(df["time"], errors="coerce").dt.floor("min")
        df = df.dropna(subset=["time"]).copy()
        df["source_file"] = str(path)
        for idx, height in enumerate(heights):
            ws = pd.to_numeric(df[f"WS_{height}_MEAN"], errors="coerce")
            wd = pd.to_numeric(df[f"WD_{height}_MEAN"], errors="coerce")
            df[f"u_{idx}"], df[f"v_{idx}"] = _uv_from_speed_direction(ws, wd)
        chunks.append(
            df[
                ["time", "source_file"]
                + [f"u_{i}" for i in range(len(heights))]
                + [f"v_{i}" for i in range(len(heights))]
            ]
        )

    raw = pd.concat(chunks, ignore_index=True)
    value_cols = [col for col in raw.columns if col.startswith(("u_", "v_"))]
    values = raw.groupby("time", sort=True)[value_cols].mean()
    sources = raw.groupby("time", sort=True)["source_file"].agg(lambda s: sorted(set(s)))
    series = values.reset_index()
    series["source_files"] = sources.values
    return series, [str(path) for path in files]


def build_hourly_from_series(series: pd.DataFrame, height_count: int, resolution_minutes: int) -> pd.DataFrame:
    if 60 % resolution_minutes != 0:
        raise ValueError(f"resolution_minutes must divide 60, got {resolution_minutes}")
    steps_per_hour = 60 // resolution_minutes
    time_to_idx = {pd.Timestamp(row.time): idx for idx, row in series.iterrows()}
    rows: list[dict[str, Any]] = []
    for time_value in series["time"]:
        timestamp = pd.Timestamp(time_value)
        if timestamp.minute != 0:
            continue
        window = [
            timestamp - pd.Timedelta(minutes=resolution_minutes * offset)
            for offset in range(steps_per_hour - 1, -1, -1)
        ]
        if any(time not in time_to_idx for time in window):
            continue
        indices = [time_to_idx[time] for time in window]
        row: dict[str, Any] = {"hour_time": timestamp}
        source_files = set()
        for idx in indices:
            source_files.update(series.iloc[idx]["source_files"])
        row["source_files"] = sorted(source_files)
        for h in range(height_count):
            row[f"u_{h}"] = series.iloc[indices][f"u_{h}"].mean()
            row[f"v_{h}"] = series.iloc[indices][f"v_{h}"].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def build_samples(config: dict[str, Any]) -> tuple[list[SampleRecord], dict[str, Any]]:
    data_cfg = config["data"]
    samples_dir = Path(config["paths"]["samples_dir"])
    samples_dir.mkdir(parents=True, exist_ok=True)
    target_resolution_minutes = int(data_cfg.get("target_resolution_minutes", 1))
    series, files = read_dufeng_resolution(config, target_resolution_minutes)
    heights = [int(h) for h in data_cfg["selected_heights"]]
    height_count = len(heights)
    hourly = build_hourly_from_series(series, height_count, target_resolution_minutes)
    if hourly.empty:
        raise RuntimeError(f"No complete hourly windows were built from Dufeng {target_resolution_minutes}min data.")

    context_hours = int(data_cfg["context_hours"])
    target_steps = int(data_cfg["target_steps"])
    expected_target_steps = 60 // target_resolution_minutes
    if target_steps != expected_target_steps:
        raise ValueError(
            f"target_steps={target_steps} is inconsistent with target_resolution_minutes={target_resolution_minutes}; "
            f"expected {expected_target_steps}."
        )
    station_id = str(data_cfg.get("station_id", "dufeng"))
    station_label = _sanitize(station_id)

    target_times_available = [pd.Timestamp(t) for t in series["time"]]
    hour_times = [pd.Timestamp(t) for t in hourly["hour_time"]]
    target_time_to_idx = {time: idx for idx, time in enumerate(target_times_available)}
    hour_time_to_idx = {time: idx for idx, time in enumerate(hour_times)}
    target_u = series[[f"u_{i}" for i in range(height_count)]].to_numpy(dtype=np.float32)
    target_v = series[[f"v_{i}" for i in range(height_count)]].to_numpy(dtype=np.float32)
    hour_u = hourly[[f"u_{i}" for i in range(height_count)]].to_numpy(dtype=np.float32)
    hour_v = hourly[[f"v_{i}" for i in range(height_count)]].to_numpy(dtype=np.float32)

    records: list[SampleRecord] = []
    for global_hour_index, center_time in enumerate(hour_times):
        context_times = [center_time - pd.Timedelta(hours=offset) for offset in range(context_hours - 1, -1, -1)]
        target_times = [
            center_time - pd.Timedelta(minutes=target_resolution_minutes * offset)
            for offset in range(target_steps - 1, -1, -1)
        ]
        if any(time not in hour_time_to_idx for time in context_times):
            continue
        if any(time not in target_time_to_idx for time in target_times):
            continue
        context_indices = [hour_time_to_idx[time] for time in context_times]
        target_indices = [target_time_to_idx[time] for time in target_times]

        x_hourly = np.stack([hour_u[context_indices, :].T, hour_v[context_indices, :].T], axis=0).astype(np.float32)
        y_target = np.stack([target_u[target_indices, :].T, target_v[target_indices, :].T], axis=0).astype(np.float32)
        if not np.isfinite(x_hourly).all() or not np.isfinite(y_target).all():
            continue

        x_mask = np.ones_like(x_hourly, dtype=bool)
        y_mask = np.ones_like(y_target, dtype=bool)
        target_hour = x_hourly[:, :, -1:]
        baseline_repeat = np.repeat(target_hour, target_steps, axis=-1)
        baseline_linear = baseline_repeat.copy()
        center_time_str = _time_string(center_time)
        filename = f"sample_dufeng_{_sanitize(center_time_str)}_station-{station_label}_g{global_hour_index:06d}.pt"
        sample_path = samples_dir / filename
        source_target_files = sorted({f for idx in target_indices for f in series.iloc[idx]["source_files"]})
        source_hour_files = sorted({f for idx in context_indices for f in hourly.iloc[idx]["source_files"]})

        torch.save(
            {
                "X_hourly": torch.from_numpy(x_hourly).float(),
                "Y_10min": torch.from_numpy(y_target).float(),
                f"Y_{target_resolution_minutes}min": torch.from_numpy(y_target).float(),
                "valid_mask": torch.from_numpy(y_mask).bool(),
                "x_valid_mask": torch.from_numpy(x_mask).bool(),
                "baseline_repeat": torch.from_numpy(baseline_repeat).float(),
                "baseline_linear": torch.from_numpy(baseline_linear).float(),
                "station_id": station_id,
                "station_index": 0,
                "center_hour_index": int(global_hour_index),
                "global_hour_index": int(global_hour_index),
                "context_hour_indices": [int(i) for i in context_indices],
                "target_10min_indices": [int(i) for i in target_indices],
                f"target_{target_resolution_minutes}min_indices": [int(i) for i in target_indices],
                "center_time": center_time_str,
                "context_times": [_time_string(t) for t in context_times],
                "target_times": [_time_string(t) for t in target_times],
                "source_id": "dufeng_xlsx",
                "source_format": f"xlsx_{target_resolution_minutes}min",
                "source_hour_files": source_hour_files,
                "source_target_files": source_target_files,
                "selected_heights": heights,
                "selected_heights_agl": heights,
                "observed_column_heights": [int(h) for h in data_cfg["source_column_heights"]],
                "height_reference": data_cfg.get("height_reference", "dufeng_excel_columns"),
                "target_resolution": f"{target_resolution_minutes}min",
                "target_resolution_minutes": target_resolution_minutes,
                "channel_names": ["u", "v"],
                "context_alignment": "causal_last",
            },
            sample_path,
        )
        records.append(SampleRecord(str(sample_path), center_time_str))

    manifest_extra = {
        "raw_file_count": len(files),
        "target_rows": int(len(series)),
        "hourly_rows": int(len(hourly)),
        "raw_files": files,
    }
    return records, manifest_extra


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiments/exp_dufeng_1h_to_1min_v1.yaml")
    parser.add_argument("--dataset-id", default=None, help="Write processed data under data/datasets/<dataset-id>.")
    args = parser.parse_args()

    config = load_config(args.config)
    configure_dataset_paths(config, args.dataset_id)
    ensure_dirs(config)
    records, manifest_extra = build_samples(config)
    if not records:
        raise RuntimeError("No valid Dufeng samples were generated.")

    splits = write_time_splits(records, config["paths"]["split_dir"], config)
    compute_normalization_stats(
        splits["train"],
        config["normalization"]["stats_path"],
        float(config["data"]["missing_value"]),
    )

    dataset_dir = Path(config["paths"]["processed_dir"])
    unique_times = sorted({record.center_time for record in records})
    manifest = {
        "dataset_id": args.dataset_id or config.get("dataset_id") or dataset_dir.name,
        "created_at_utc": utc_now_iso(),
        "git_commit": get_git_commit(),
        "config_path": str(args.config),
        "source_id": "dufeng_xlsx",
        "sample_count": len(records),
        "split_counts": {name: len(paths) for name, paths in splits.items()},
        "center_time_start": unique_times[0] if unique_times else None,
        "center_time_end": unique_times[-1] if unique_times else None,
        "selected_heights": config["data"]["selected_heights"],
        "height_reference": config["data"]["height_reference"],
        "context_hours": config["data"]["context_hours"],
        "target_steps": config["data"]["target_steps"],
        "target_resolution": f"{int(config['data'].get('target_resolution_minutes', 1))}min",
        "target_resolution_minutes": int(config["data"].get("target_resolution_minutes", 1)),
        "dataset": config.get("dataset", {}),
        "paths": {
            "raw_dir": config["paths"]["raw_dir"],
            "samples_dir": config["paths"]["samples_dir"],
            "split_dir": config["paths"]["split_dir"],
            "stats_path": config["normalization"]["stats_path"],
        },
        **manifest_extra,
    }
    snapshot_config(config, dataset_dir)
    copy_config_file(args.config, dataset_dir)
    save_json(manifest, dataset_dir / "manifest.json")
    write_notes(dataset_dir / "notes.md", f"Dataset {manifest['dataset_id']}")
    print(
        f"Generated {len(records)} Dufeng {manifest['target_resolution']} samples: "
        f"train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}"
    )


if __name__ == "__main__":
    main()
