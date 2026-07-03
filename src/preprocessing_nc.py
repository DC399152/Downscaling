from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable

import numpy as np
import torch

from .data_sources.era5_pressure import ERA5PressureNearest


@dataclass
class SampleRecord:
    path: str
    center_time: str


def _time_values_to_minutes(time_values: np.ndarray) -> np.ndarray:
    time_values = np.asarray(time_values)
    if np.issubdtype(time_values.dtype, np.datetime64):
        return time_values.astype("datetime64[m]")
    raise TypeError("Cross-day preprocessing requires decoded datetime64 time values.")


def _time_key(value: np.datetime64) -> np.datetime64:
    return np.datetime64(value, "m")


def _time_string(value: np.datetime64) -> str:
    return str(np.datetime_as_string(np.datetime64(value, "m"), unit="m"))


def _target_offsets(target_steps: int, target_time_alignment: str) -> list[np.timedelta64]:
    if target_time_alignment == "end":
        return [np.timedelta64(-10 * (target_steps - 1 - i), "m") for i in range(target_steps)]
    if target_time_alignment == "start":
        return [np.timedelta64(10 * i, "m") for i in range(target_steps)]
    raise ValueError(f"Unsupported target_time_alignment: {target_time_alignment}")


def _target_slice_bounds(hour_index: int, target_steps: int, target_time_alignment: str) -> tuple[int, int]:
    if target_time_alignment == "end":
        return target_steps * hour_index - (target_steps - 1), target_steps * hour_index + 1
    if target_time_alignment == "start":
        start = target_steps * hour_index
        return start, start + target_steps
    raise ValueError(f"Unsupported target_time_alignment: {target_time_alignment}")


def pair_nc_files(raw_3600s_dir: str | Path, raw_600s_dir: str | Path) -> list[tuple[Path, Path, str]]:
    files_3600 = {p.name.replace("_3600s.nc", ""): p for p in Path(raw_3600s_dir).glob("*_3600s.nc")}
    files_600 = {p.name.replace("_600s.nc", ""): p for p in Path(raw_600s_dir).glob("*_600s.nc")}
    if not files_3600 and not files_600:
        raw_dir = Path(raw_3600s_dir).parent
        files_3600 = {p.name.replace("_3600s.nc", ""): p for p in raw_dir.glob("*_3600s.nc")}
        files_600 = {p.name.replace("_600s.nc", ""): p for p in raw_dir.glob("*_600s.nc")}
    pairs = []
    for prefix in sorted(set(files_3600) & set(files_600)):
        pairs.append((files_3600[prefix], files_600[prefix], prefix))
    return pairs


def _decode_values(values: Iterable[Any]) -> list[str]:
    decoded = []
    for value in values:
        if isinstance(value, bytes):
            decoded.append(value.decode("utf-8", errors="ignore").strip())
        elif hasattr(value, "tobytes") and getattr(value, "ndim", 0) > 0:
            raw = value.tobytes().decode("utf-8", errors="ignore").strip()
            decoded.append(raw or str(len(decoded)))
        else:
            decoded.append(str(value))
    return decoded


def open_nc_arrays(path: str | Path, variables: list[str]) -> Dict[str, Any]:
    metadata_vars = [
        "time",
        "altitude",
        "station_lat",
        "station_lon",
        "station_altitude",
        "station_height",
    ]
    try:
        import xarray as xr

        with xr.open_dataset(path) as ds:
            arrays = {var: ds[var].values for var in variables + metadata_vars if var in ds}
            arrays["station"] = (
                _decode_values(ds["station"].values) if "station" in ds else None
            )
            return arrays
    except Exception:
        import h5py

        with h5py.File(path, "r") as f:
            arrays = {var: f[var][()] for var in variables + metadata_vars if var in f}
            arrays["station"] = _decode_values(f["station"][()]) if "station" in f else None
            return arrays


def find_height_indices(altitude: np.ndarray, selected_heights: list[float], max_diff: float) -> tuple[list[int], list[float]]:
    altitude = np.asarray(altitude, dtype=float).reshape(-1)
    indices: list[int] = []
    actual: list[float] = []
    for height in selected_heights:
        exact = np.where(altitude == float(height))[0]
        if exact.size:
            idx = int(exact[0])
        else:
            idx = int(np.argmin(np.abs(altitude - float(height))))
            diff = abs(float(altitude[idx]) - float(height))
            if diff > max_diff:
                raise ValueError(
                    f"Height {height} m not found within {max_diff} m. "
                    f"Nearest is {altitude[idx]} m."
                )
        indices.append(idx)
        actual.append(float(altitude[idx]))
    return indices, actual


def _time_to_string(time_values: np.ndarray, k: int, prefix: str) -> str:
    value = time_values[k] if k < len(time_values) else k
    try:
        if np.issubdtype(np.asarray(value).dtype, np.datetime64):
            return str(np.datetime_as_string(value, unit="m"))
    except TypeError:
        pass
    return f"{prefix}_k{k:04d}_time-{value}"


def _sanitize(value: str) -> str:
    keep = []
    for ch in str(value):
        keep.append(ch if ch.isalnum() or ch in ("-", "_") else "-")
    return "".join(keep).strip("-") or "unknown"


def _valid_mask(array: np.ndarray, missing_value: float) -> np.ndarray:
    return np.isfinite(array) & (array != missing_value)


def _station_value(arrays: Dict[str, Any], key: str, station_index: int) -> float | None:
    values = arrays.get(key)
    if values is None:
        return None
    values = np.asarray(values)
    if values.ndim == 0:
        return float(values)
    return float(values[station_index])


def station_height_selection(
    altitude: np.ndarray,
    station_id: str,
    station_index: int,
    hourly: Dict[str, Any],
    data_cfg: Dict[str, Any],
) -> Dict[str, Any]:
    selected_heights_agl = [float(h) for h in data_cfg["selected_heights"]]
    height_reference = data_cfg.get("height_reference", "asl")
    station_altitude = _station_value(hourly, "station_altitude", station_index)
    station_height = _station_value(hourly, "station_height", station_index)
    station_lat = _station_value(hourly, "station_lat", station_index)
    station_lon = _station_value(hourly, "station_lon", station_index)

    if height_reference == "asl":
        target_asl = selected_heights_agl
        station_altitude_ref = None
        actual_agl_true = None
        height_offset = None
    elif height_reference == "agl_station_altitude":
        if station_altitude is None:
            raise ValueError("height_reference='agl_station_altitude' requires station_altitude.")
        station_altitude_ref = station_altitude
        target_asl = [station_altitude_ref + h for h in selected_heights_agl]
        height_offset = 0.0
    elif height_reference == "agl_rounded_station_altitude":
        refs = data_cfg.get("station_altitude_ref", {})
        if station_id not in refs:
            raise KeyError(f"Missing station_altitude_ref for station {station_id}.")
        if station_altitude is None:
            raise ValueError("height_reference='agl_rounded_station_altitude' requires station_altitude.")
        station_altitude_ref = float(refs[station_id])
        target_asl = [station_altitude_ref + h for h in selected_heights_agl]
        height_offset = station_altitude_ref - station_altitude
    else:
        raise ValueError(f"Unsupported height_reference: {height_reference}")

    height_indices, actual_heights_asl = find_height_indices(
        altitude,
        target_asl,
        float(data_cfg["max_height_diff"]),
    )
    if station_altitude is not None:
        actual_agl_true = [float(h - station_altitude) for h in actual_heights_asl]
    else:
        actual_agl_true = None

    return {
        "height_reference": height_reference,
        "height_indices": height_indices,
        "selected_heights_agl": selected_heights_agl,
        "target_heights_asl": [float(h) for h in target_asl],
        "actual_heights_asl": actual_heights_asl,
        "actual_heights_agl_true": actual_agl_true,
        "station_altitude": station_altitude,
        "station_altitude_ref": station_altitude_ref,
        "station_height": station_height,
        "station_lat": station_lat,
        "station_lon": station_lon,
        "height_offset_to_true_agl": height_offset,
    }


def build_samples_for_pair(
    path_3600: str | Path,
    path_600: str | Path,
    prefix: str,
    samples_dir: str | Path,
    config: Dict[str, Any],
) -> list[SampleRecord]:
    data_cfg = config["data"]
    variables = data_cfg["input_variables"]
    missing_value = float(data_cfg["missing_value"])
    context_hours = int(data_cfg["context_hours"])
    target_steps = int(data_cfg["target_steps"])
    target_time_alignment = data_cfg.get("target_time_alignment", "end")
    half_context = context_hours // 2

    hourly = open_nc_arrays(path_3600, variables)
    tenmin = open_nc_arrays(path_600, variables)

    u_3600_full = np.asarray(hourly["u"])
    v_3600_full = np.asarray(hourly["v"])
    u_600_full = np.asarray(tenmin["u"])
    v_600_full = np.asarray(tenmin["v"])

    n_station, n_hourly, _ = u_3600_full.shape
    n_10min = u_600_full.shape[1]
    station_ids = hourly.get("station") or [f"station-{i}" for i in range(n_station)]
    samples_dir = Path(samples_dir)
    samples_dir.mkdir(parents=True, exist_ok=True)

    records: list[SampleRecord] = []
    center_idx = half_context
    alpha = np.arange(target_steps, dtype=np.float32) / float(target_steps)

    for station_index in range(n_station):
        station_id = station_ids[station_index] if station_index < len(station_ids) else f"station-{station_index}"
        station_label = _sanitize(station_id if station_id else f"station-{station_index}")
        height_meta = station_height_selection(
            np.asarray(hourly["altitude"]),
            str(station_id),
            station_index,
            hourly,
            data_cfg,
        )
        height_indices = height_meta["height_indices"]
        u_3600 = u_3600_full[:, :, height_indices]
        v_3600 = v_3600_full[:, :, height_indices]
        u_600 = u_600_full[:, :, height_indices]
        v_600 = v_600_full[:, :, height_indices]
        for k in range(n_hourly):
            target_start, target_end = _target_slice_bounds(k, target_steps, target_time_alignment)
            if k - half_context < 0 or k + half_context >= n_hourly:
                continue
            if target_start < 0 or target_end > n_10min:
                continue

            x_u = u_3600[station_index, k - half_context : k + half_context + 1, :]
            x_v = v_3600[station_index, k - half_context : k + half_context + 1, :]
            y_slice = slice(target_start, target_end)
            y_u = u_600[station_index, y_slice, :]
            y_v = v_600[station_index, y_slice, :]

            x_hourly = np.stack([x_u.T, x_v.T], axis=0).astype(np.float32)
            y_10min = np.stack([y_u.T, y_v.T], axis=0).astype(np.float32)
            x_mask = _valid_mask(x_hourly, missing_value)
            y_mask = _valid_mask(y_10min, missing_value)

            if float(x_mask.mean()) < float(data_cfg["min_valid_ratio_x"]):
                continue
            x_valid_ratio_by_hour = x_mask.mean(axis=(0, 1))
            if np.any(x_valid_ratio_by_hour < float(data_cfg.get("min_valid_ratio_x_per_hour", 0.0))):
                continue
            center_valid_ratio = float(x_mask[:, :, center_idx].mean())
            if center_valid_ratio < float(data_cfg.get("min_valid_ratio_x_center", 0.0)):
                continue
            if float(y_mask.mean()) < float(data_cfg["min_valid_ratio_y"]):
                continue

            x_hourly = np.where(np.isnan(x_hourly), missing_value, x_hourly)
            y_10min = np.where(np.isnan(y_10min), missing_value, y_10min)
            x_center = x_hourly[:, :, center_idx : center_idx + 1]
            baseline_repeat = np.repeat(x_center, target_steps, axis=-1)
            if center_idx + 1 < context_hours:
                x_next = x_hourly[:, :, center_idx + 1]
                baseline_linear = np.stack(
                    [(1.0 - a) * x_hourly[:, :, center_idx] + a * x_next for a in alpha],
                    axis=-1,
                )
            else:
                baseline_linear = baseline_repeat.copy()

            center_time = _time_to_string(np.asarray(hourly["time"]), k, prefix)
            filename = f"sample_{_sanitize(center_time)}_station-{station_label}_k{k:04d}.pt"
            sample_path = samples_dir / filename
            torch.save(
                {
                    "X_hourly": torch.from_numpy(x_hourly).float(),
                    "Y_10min": torch.from_numpy(y_10min).float(),
                    "valid_mask": torch.from_numpy(y_mask).bool(),
                    "x_valid_mask": torch.from_numpy(x_mask).bool(),
                    "baseline_repeat": torch.from_numpy(baseline_repeat).float(),
                    "baseline_linear": torch.from_numpy(baseline_linear).float(),
                    "station_id": str(station_id) if station_id else f"station-{station_index}",
                    "station_index": int(station_index),
                    "center_hour_index": int(k),
                    "target_10min_start_index": int(target_start),
                    "target_10min_end_index_exclusive": int(target_end),
                    "target_time_alignment": target_time_alignment,
                    "center_time": center_time,
                    "source_3600s": str(path_3600),
                    "source_600s": str(path_600),
                    "selected_heights": list(data_cfg["selected_heights"]),
                    "selected_heights_agl": height_meta["selected_heights_agl"],
                    "height_reference": height_meta["height_reference"],
                    "height_indices": height_meta["height_indices"],
                    "target_heights_asl": height_meta["target_heights_asl"],
                    "actual_heights_asl": height_meta["actual_heights_asl"],
                    "actual_heights_agl_true": height_meta["actual_heights_agl_true"],
                    "station_altitude": height_meta["station_altitude"],
                    "station_altitude_ref": height_meta["station_altitude_ref"],
                    "station_height": height_meta["station_height"],
                    "station_lat": height_meta["station_lat"],
                    "station_lon": height_meta["station_lon"],
                    "height_offset_to_true_agl": height_meta["height_offset_to_true_agl"],
                    "channel_names": ["u", "v"],
                },
                sample_path,
            )
            records.append(SampleRecord(str(sample_path), center_time))
    return records


def _save_sequence_sample(
    *,
    sample_path: Path,
    x_hourly: np.ndarray,
    y_10min: np.ndarray,
    x_mask: np.ndarray,
    y_mask: np.ndarray,
    target_steps: int,
    center_idx: int,
    station_id: str,
    station_index: int,
    center_time: str,
    center_hour_index: int,
    global_hour_index: int,
    context_indices: list[int],
    target_indices: list[int],
    context_times: list[str],
    target_times: list[str],
    source_3600s_files: list[str],
    source_600s_files: list[str],
    height_meta: Dict[str, Any],
    data_cfg: Dict[str, Any],
    auxiliary_payload: Dict[str, Any] | None = None,
) -> None:
    x_center = x_hourly[:, :, center_idx : center_idx + 1]
    baseline_repeat = np.repeat(x_center, target_steps, axis=-1)
    if center_idx + 1 < x_hourly.shape[-1]:
        alpha = np.arange(target_steps, dtype=np.float32) / float(target_steps)
        x_next = x_hourly[:, :, center_idx + 1]
        baseline_linear = np.stack(
            [(1.0 - a) * x_hourly[:, :, center_idx] + a * x_next for a in alpha],
            axis=-1,
        )
    else:
        baseline_linear = baseline_repeat.copy()

    sample = {
            "X_hourly": torch.from_numpy(x_hourly).float(),
            "Y_10min": torch.from_numpy(y_10min).float(),
            "valid_mask": torch.from_numpy(y_mask).bool(),
            "x_valid_mask": torch.from_numpy(x_mask).bool(),
            "baseline_repeat": torch.from_numpy(baseline_repeat).float(),
            "baseline_linear": torch.from_numpy(baseline_linear).float(),
            "station_id": station_id,
            "station_index": int(station_index),
            "center_hour_index": int(center_hour_index),
            "global_hour_index": int(global_hour_index),
            "context_hour_indices": [int(i) for i in context_indices],
            "target_10min_indices": [int(i) for i in target_indices],
            "target_10min_start_index": int(target_indices[0]),
            "target_10min_end_index_exclusive": int(target_indices[-1] + 1),
            "center_time": center_time,
            "context_alignment": data_cfg.get("context_alignment", "centered"),
            "target_time_alignment": data_cfg.get("target_time_alignment", "end"),
            "context_times": context_times,
            "target_times": target_times,
            "source_3600s_files": source_3600s_files,
            "source_600s_files": source_600s_files,
            "selected_heights": list(data_cfg["selected_heights"]),
            "selected_heights_agl": height_meta["selected_heights_agl"],
            "height_reference": height_meta["height_reference"],
            "height_indices": height_meta["height_indices"],
            "target_heights_asl": height_meta["target_heights_asl"],
            "actual_heights_asl": height_meta["actual_heights_asl"],
            "actual_heights_agl_true": height_meta["actual_heights_agl_true"],
            "station_altitude": height_meta["station_altitude"],
            "station_altitude_ref": height_meta["station_altitude_ref"],
            "station_height": height_meta["station_height"],
            "station_lat": height_meta["station_lat"],
            "station_lon": height_meta["station_lon"],
            "height_offset_to_true_agl": height_meta["height_offset_to_true_agl"],
            "channel_names": ["u", "v"],
    }
    if auxiliary_payload:
        for key, value in auxiliary_payload.items():
            if isinstance(value, np.ndarray):
                tensor = torch.from_numpy(value)
                sample[key] = tensor.bool() if value.dtype == bool else tensor.float()
            else:
                sample[key] = value
    torch.save(sample, sample_path)


def build_samples_from_sequence(
    pairs: list[tuple[Path, Path, str]],
    samples_dir: str | Path,
    config: Dict[str, Any],
) -> list[SampleRecord]:
    """Build samples after concatenating all daily files by true timestamps."""
    data_cfg = config["data"]
    variables = data_cfg["input_variables"]
    missing_value = float(data_cfg["missing_value"])
    context_hours = int(data_cfg["context_hours"])
    target_steps = int(data_cfg["target_steps"])
    context_alignment = data_cfg.get("context_alignment", "centered")
    target_time_alignment = data_cfg.get("target_time_alignment", "end")
    if context_alignment == "causal_last":
        center_idx = context_hours - 1
        hour_offsets = [
            np.timedelta64(offset, "h") for offset in range(-(context_hours - 1), 1)
        ]
    elif context_alignment == "centered":
        if context_hours % 2 == 0:
            raise ValueError("context_hours must be odd when context_alignment='centered'.")
        half_context = context_hours // 2
        center_idx = half_context
        hour_offsets = [
            np.timedelta64(offset, "h") for offset in range(-half_context, half_context + 1)
        ]
    else:
        raise ValueError(f"Unsupported context_alignment: {context_alignment}")
    samples_dir = Path(samples_dir)
    samples_dir.mkdir(parents=True, exist_ok=True)
    auxiliary_cfg = config.get("auxiliary", {})
    era5_reader = None
    if auxiliary_cfg.get("use_era5", False):
        era5_reader = ERA5PressureNearest(
            auxiliary_cfg["era5_dir"],
            auxiliary_cfg.get("era5_variables", ["t", "r"]),
            auxiliary_cfg.get("era5_pressure_levels"),
        )

    if not pairs:
        return []

    first_hourly = open_nc_arrays(pairs[0][0], variables)
    station_ids = first_hourly.get("station") or [
        f"station-{i}" for i in range(np.asarray(first_hourly["u"]).shape[0])
    ]
    n_station = len(station_ids)

    station_sequences: list[dict[str, Any]] = []
    for station_index, station_id in enumerate(station_ids):
        height_meta = station_height_selection(
            np.asarray(first_hourly["altitude"]),
            str(station_id),
            station_index,
            first_hourly,
            data_cfg,
        )
        station_sequences.append(
            {
                "station_id": str(station_id),
                "height_meta": height_meta,
                "hour_u": [],
                "hour_v": [],
                "hour_times": [],
                "hour_sources": [],
                "hour_local_indices": [],
                "ten_u": [],
                "ten_v": [],
                "ten_times": [],
                "ten_sources": [],
            }
        )

    for path_3600, path_600, _prefix in pairs:
        hourly = open_nc_arrays(path_3600, variables)
        tenmin = open_nc_arrays(path_600, variables)
        hour_times = _time_values_to_minutes(hourly["time"])
        ten_times = _time_values_to_minutes(tenmin["time"])
        u_hour_full = np.asarray(hourly["u"])
        v_hour_full = np.asarray(hourly["v"])
        u_ten_full = np.asarray(tenmin["u"])
        v_ten_full = np.asarray(tenmin["v"])

        for station_index in range(n_station):
            seq = station_sequences[station_index]
            height_indices = seq["height_meta"]["height_indices"]
            seq["hour_u"].append(u_hour_full[station_index][:, height_indices])
            seq["hour_v"].append(v_hour_full[station_index][:, height_indices])
            seq["hour_times"].extend([_time_key(t) for t in hour_times])
            seq["hour_sources"].extend([str(path_3600)] * len(hour_times))
            seq["hour_local_indices"].extend(list(range(len(hour_times))))
            seq["ten_u"].append(u_ten_full[station_index][:, height_indices])
            seq["ten_v"].append(v_ten_full[station_index][:, height_indices])
            seq["ten_times"].extend([_time_key(t) for t in ten_times])
            seq["ten_sources"].extend([str(path_600)] * len(ten_times))

    records: list[SampleRecord] = []
    target_offsets = _target_offsets(target_steps, target_time_alignment)

    for station_index, seq in enumerate(station_sequences):
        hour_u = np.concatenate(seq["hour_u"], axis=0)
        hour_v = np.concatenate(seq["hour_v"], axis=0)
        ten_u = np.concatenate(seq["ten_u"], axis=0)
        ten_v = np.concatenate(seq["ten_v"], axis=0)
        hour_times = list(seq["hour_times"])
        ten_times = list(seq["ten_times"])
        hour_time_to_idx = {time: idx for idx, time in enumerate(hour_times)}
        ten_time_to_idx = {time: idx for idx, time in enumerate(ten_times)}
        station_id = seq["station_id"]
        station_label = _sanitize(station_id if station_id else f"station-{station_index}")

        for global_hour_index, center_time_value in enumerate(hour_times):
            context_times_values = [_time_key(center_time_value + offset) for offset in hour_offsets]
            target_times_values = [_time_key(center_time_value + offset) for offset in target_offsets]
            if any(time not in hour_time_to_idx for time in context_times_values):
                continue
            if any(time not in ten_time_to_idx for time in target_times_values):
                continue

            context_indices = [hour_time_to_idx[time] for time in context_times_values]
            target_indices = [ten_time_to_idx[time] for time in target_times_values]
            x_u = hour_u[context_indices, :]
            x_v = hour_v[context_indices, :]
            y_u = ten_u[target_indices, :]
            y_v = ten_v[target_indices, :]

            x_hourly = np.stack([x_u.T, x_v.T], axis=0).astype(np.float32)
            y_10min = np.stack([y_u.T, y_v.T], axis=0).astype(np.float32)
            x_mask = _valid_mask(x_hourly, missing_value)
            y_mask = _valid_mask(y_10min, missing_value)

            if float(x_mask.mean()) < float(data_cfg["min_valid_ratio_x"]):
                continue
            x_valid_ratio_by_hour = x_mask.mean(axis=(0, 1))
            if np.any(x_valid_ratio_by_hour < float(data_cfg.get("min_valid_ratio_x_per_hour", 0.0))):
                continue
            center_valid_ratio = float(x_mask[:, :, center_idx].mean())
            if center_valid_ratio < float(data_cfg.get("min_valid_ratio_x_center", 0.0)):
                continue
            if float(y_mask.mean()) < float(data_cfg["min_valid_ratio_y"]):
                continue

            x_hourly = np.where(np.isnan(x_hourly), missing_value, x_hourly)
            y_10min = np.where(np.isnan(y_10min), missing_value, y_10min)
            center_time = _time_string(center_time_value)
            filename = (
                f"sample_{_sanitize(center_time)}_station-{station_label}_"
                f"g{global_hour_index:06d}.pt"
            )
            sample_path = samples_dir / filename
            source_3600s_files = sorted({seq["hour_sources"][idx] for idx in context_indices})
            source_600s_files = sorted({seq["ten_sources"][idx] for idx in target_indices})
            context_times = [_time_string(time) for time in context_times_values]
            target_times = [_time_string(time) for time in target_times_values]
            center_hour_index = int(seq["hour_local_indices"][global_hour_index])
            auxiliary_payload = None
            if era5_reader is not None:
                station_lat = seq["height_meta"].get("station_lat")
                station_lon = seq["height_meta"].get("station_lon")
                if station_lat is None or station_lon is None:
                    continue
                auxiliary_payload = era5_reader.extract_context(
                    latitude=float(station_lat),
                    longitude=float(station_lon),
                    context_times=context_times,
                )
                if auxiliary_payload is None:
                    continue

            _save_sequence_sample(
                sample_path=sample_path,
                x_hourly=x_hourly,
                y_10min=y_10min,
                x_mask=x_mask,
                y_mask=y_mask,
                target_steps=target_steps,
                center_idx=center_idx,
                station_id=station_id,
                station_index=station_index,
                center_time=center_time,
                center_hour_index=center_hour_index,
                global_hour_index=global_hour_index,
                context_indices=context_indices,
                target_indices=target_indices,
                context_times=context_times,
                target_times=target_times,
                source_3600s_files=source_3600s_files,
                source_600s_files=source_600s_files,
                height_meta=seq["height_meta"],
                data_cfg=data_cfg,
                auxiliary_payload=auxiliary_payload,
            )
            records.append(SampleRecord(str(sample_path), center_time))
    return records


def write_time_splits(records: list[SampleRecord], split_dir: str | Path, config: Dict[str, Any]) -> dict[str, list[str]]:
    split_cfg = config["split"]
    grouped: dict[str, list[str]] = defaultdict(list)
    for record in records:
        grouped[record.center_time].append(record.path)

    unique_times = sorted(grouped)
    n = len(unique_times)
    n_train = int(n * float(split_cfg["train_ratio"]))
    n_val = int(n * float(split_cfg["val_ratio"]))
    train_times = set(unique_times[:n_train])
    val_times = set(unique_times[n_train : n_train + n_val])
    test_times = set(unique_times[n_train + n_val :])

    splits = {"train": [], "val": [], "test": []}
    for time_key in unique_times:
        target = "train" if time_key in train_times else "val" if time_key in val_times else "test"
        splits[target].extend(sorted(grouped[time_key]))

    split_dir = Path(split_dir)
    split_dir.mkdir(parents=True, exist_ok=True)
    for name, paths in splits.items():
        with open(split_dir / f"{name}.txt", "w", encoding="utf-8") as f:
            for path in paths:
                f.write(f"{path}\n")
    return splits


def compute_normalization_stats(train_paths: list[str], stats_path: str | Path, missing_value: float) -> dict[str, torch.Tensor]:
    x_sum = torch.zeros(2, dtype=torch.float64)
    y_sum = torch.zeros(2, dtype=torch.float64)
    x_sq = torch.zeros(2, dtype=torch.float64)
    y_sq = torch.zeros(2, dtype=torch.float64)
    x_count = torch.zeros(2, dtype=torch.float64)
    y_count = torch.zeros(2, dtype=torch.float64)
    era5_sum = None
    era5_sq = None
    era5_count = None
    era5_variables = None
    era5_pressure_levels = None

    for path in train_paths:
        sample = torch.load(path, map_location="cpu", weights_only=False)
        x = sample["X_hourly"].double()
        y = sample["Y_10min"].double()
        xm = sample["x_valid_mask"].bool() & torch.isfinite(x) & (x != missing_value)
        ym = sample["valid_mask"].bool() & torch.isfinite(y) & (y != missing_value)
        for c in range(2):
            xv = x[c][xm[c]]
            yv = y[c][ym[c]]
            x_sum[c] += xv.sum()
            y_sum[c] += yv.sum()
            x_sq[c] += (xv * xv).sum()
            y_sq[c] += (yv * yv).sum()
            x_count[c] += xv.numel()
            y_count[c] += yv.numel()
        if "era5_pressure" in sample:
            era5 = sample["era5_pressure"].double()
            era5_mask = sample.get("era5_valid_mask", torch.isfinite(era5)).bool() & torch.isfinite(era5)
            if era5_sum is None:
                n_era5_vars = era5.shape[0]
                era5_sum = torch.zeros(n_era5_vars, dtype=torch.float64)
                era5_sq = torch.zeros(n_era5_vars, dtype=torch.float64)
                era5_count = torch.zeros(n_era5_vars, dtype=torch.float64)
                era5_variables = sample.get("era5_variables")
                era5_pressure_levels = sample.get("era5_pressure_levels")
            for c in range(era5.shape[0]):
                values = era5[c][era5_mask[c]]
                era5_sum[c] += values.sum()
                era5_sq[c] += (values * values).sum()
                era5_count[c] += values.numel()

    x_mean = x_sum / x_count.clamp_min(1)
    y_mean = y_sum / y_count.clamp_min(1)
    x_var = x_sq / x_count.clamp_min(1) - x_mean * x_mean
    y_var = y_sq / y_count.clamp_min(1) - y_mean * y_mean
    stats = {
        "x_mean": x_mean.float(),
        "x_std": torch.sqrt(x_var.clamp_min(1e-12)).float(),
        "y_mean": y_mean.float(),
        "y_std": torch.sqrt(y_var.clamp_min(1e-12)).float(),
        "channel_names": ["u", "v"],
    }
    if era5_sum is not None and era5_sq is not None and era5_count is not None:
        era5_mean = era5_sum / era5_count.clamp_min(1)
        era5_var = era5_sq / era5_count.clamp_min(1) - era5_mean * era5_mean
        stats.update(
            {
                "era5_mean": era5_mean.float(),
                "era5_std": torch.sqrt(era5_var.clamp_min(1e-12)).float(),
                "era5_variables": era5_variables,
                "era5_pressure_levels": era5_pressure_levels,
            }
        )
    stats_path = Path(stats_path)
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(stats, stats_path)
    return stats
