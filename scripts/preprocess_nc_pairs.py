from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.preprocessing_nc import (  # noqa: E402
    build_samples_from_sequence,
    compute_normalization_stats,
    pair_nc_files,
    write_time_splits,
)
from src.utils import ensure_dirs, load_config, set_seed  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(int(config["seed"]))
    ensure_dirs(config)

    pairs = pair_nc_files(config["paths"]["raw_3600s_dir"], config["paths"]["raw_600s_dir"])
    if not pairs:
        raise FileNotFoundError("No matched *_3600s.nc / *_600s.nc pairs found.")

    records = build_samples_from_sequence(pairs, config["paths"]["samples_dir"], config)
    if not records:
        raise RuntimeError("No valid samples were generated. Check masks, heights, and time lengths.")

    splits = write_time_splits(records, config["paths"]["split_dir"], config)
    compute_normalization_stats(
        splits["train"],
        config["normalization"]["stats_path"],
        float(config["data"]["missing_value"]),
    )
    print(
        f"Generated {len(records)} samples: "
        f"train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}"
    )


if __name__ == "__main__":
    main()
