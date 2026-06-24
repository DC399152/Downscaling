from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def _time_key(value: Any) -> np.datetime64:
    return np.datetime64(value, "m")


class ERA5PressureNearest:
    """In-memory nearest-neighbor reader for ERA5 pressure-level background fields."""

    def __init__(
        self,
        era5_dir: str | Path,
        variables: list[str] | tuple[str, ...] = ("t", "r"),
        pressure_levels: list[int] | tuple[int, ...] | None = None,
    ) -> None:
        self.era5_dir = Path(era5_dir)
        self.variables = list(variables)
        self.requested_pressure_levels = list(pressure_levels) if pressure_levels is not None else None
        self._loaded = False

    def _load(self) -> None:
        if self._loaded:
            return
        files = sorted(self.era5_dir.glob("*.nc"))
        if not files:
            raise FileNotFoundError(f"No ERA5 NetCDF files found in {self.era5_dir}")

        import xarray as xr

        datasets = []
        try:
            for path in files:
                datasets.append(xr.open_dataset(path))
            ds = xr.concat(datasets, dim="valid_time").sortby("valid_time")
            if self.requested_pressure_levels is not None:
                ds = ds.sel(pressure_level=self.requested_pressure_levels)

            self.times = [_time_key(t) for t in ds["valid_time"].values]
            self.time_to_index = {time: idx for idx, time in enumerate(self.times)}
            self.pressure_levels = [int(x) for x in ds["pressure_level"].values.tolist()]
            self.latitudes = np.asarray(ds["latitude"].values, dtype=np.float64)
            self.longitudes = np.asarray(ds["longitude"].values, dtype=np.float64)
            self.data = {
                var: np.asarray(ds[var].values, dtype=np.float32)
                for var in self.variables
                if var in ds
            }
            missing = [var for var in self.variables if var not in self.data]
            if missing:
                raise KeyError(f"ERA5 variables not found: {missing}")
        finally:
            for dataset in datasets:
                dataset.close()
        self._loaded = True

    def nearest_grid_point(self, latitude: float, longitude: float) -> tuple[int, int, float, float]:
        self._load()
        lat_idx = int(np.argmin(np.abs(self.latitudes - float(latitude))))
        lon_idx = int(np.argmin(np.abs(self.longitudes - float(longitude))))
        return lat_idx, lon_idx, float(self.latitudes[lat_idx]), float(self.longitudes[lon_idx])

    def extract_context(
        self,
        *,
        latitude: float,
        longitude: float,
        context_times: list[str],
    ) -> dict[str, Any] | None:
        self._load()
        time_keys = [_time_key(t) for t in context_times]
        if any(time not in self.time_to_index for time in time_keys):
            return None
        lat_idx, lon_idx, nearest_lat, nearest_lon = self.nearest_grid_point(latitude, longitude)
        time_indices = [self.time_to_index[time] for time in time_keys]
        arrays = []
        for var in self.variables:
            # Source shape: [time, pressure_level, latitude, longitude].
            values = self.data[var][time_indices, :, lat_idx, lon_idx]
            arrays.append(values.T)
        stacked = np.stack(arrays, axis=0).astype(np.float32)
        valid_mask = np.isfinite(stacked)
        if not bool(valid_mask.all()):
            return None
        return {
            "era5_pressure": stacked,
            "era5_valid_mask": valid_mask,
            "era5_variables": list(self.variables),
            "era5_pressure_levels": list(self.pressure_levels),
            "era5_nearest_lat": nearest_lat,
            "era5_nearest_lon": nearest_lon,
        }
