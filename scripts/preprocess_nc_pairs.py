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
from src.utils import (  # noqa: E402
    configure_dataset_paths,
    copy_config_file,
    ensure_dirs,
    get_git_commit,
    load_config,
    save_json,
    set_seed,
    snapshot_config,
    utc_now_iso,
    write_notes,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--dataset-id", default=None, help="Write processed data under data/datasets/<dataset-id>.")
    args = parser.parse_args()

    config = load_config(args.config)
    configure_dataset_paths(config, args.dataset_id)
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
    dataset_dir = Path(config["paths"]["processed_dir"])
    unique_times = sorted({record.center_time for record in records})
    manifest = {
        "dataset_id": args.dataset_id or config.get("dataset_id") or dataset_dir.name,
        "created_at_utc": utc_now_iso(),
        "git_commit": get_git_commit(),
        "config_path": str(args.config),
        "raw_3600s_dir": config["paths"]["raw_3600s_dir"],
        "raw_600s_dir": config["paths"]["raw_600s_dir"],
        "raw_pair_count": len(pairs),
        "sample_count": len(records),
        "split_counts": {name: len(paths) for name, paths in splits.items()},
        "center_time_start": unique_times[0] if unique_times else None,
        "center_time_end": unique_times[-1] if unique_times else None,
        "selected_heights": config["data"]["selected_heights"],
        "height_reference": config["data"].get("height_reference"),
        "station_altitude_ref": config["data"].get("station_altitude_ref"),
        "valid_ratio_thresholds": {
            "min_valid_ratio_x": config["data"]["min_valid_ratio_x"],
            "min_valid_ratio_x_per_hour": config["data"].get("min_valid_ratio_x_per_hour"),
            "min_valid_ratio_x_center": config["data"].get("min_valid_ratio_x_center"),
            "min_valid_ratio_y": config["data"]["min_valid_ratio_y"],
        },
        "target_time_alignment": config["data"].get("target_time_alignment", "end"),
        "auxiliary": config.get("auxiliary", {}),
        "paths": {
            "samples_dir": config["paths"]["samples_dir"],
            "split_dir": config["paths"]["split_dir"],
            "stats_path": config["normalization"]["stats_path"],
        },
    }
    snapshot_config(config, dataset_dir)
    copy_config_file(args.config, dataset_dir)
    save_json(manifest, dataset_dir / "manifest.json")
    write_notes(dataset_dir / "notes.md", f"Dataset {manifest['dataset_id']}")
    print(
        f"Generated {len(records)} samples: "
        f"train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}"
    )


if __name__ == "__main__":
    main()
