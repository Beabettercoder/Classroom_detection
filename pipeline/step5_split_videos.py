from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.config import load_config, resolved_paths
from utils.io import ensure_parent, write_json


def _compute_split_counts(total: int, train_ratio: float, val_ratio: float) -> tuple[int, int, int]:
    if total < 3:
        raise ValueError("At least 3 unique videos are required for train/val/test splitting.")

    train_count = max(1, int(round(total * train_ratio)))
    val_count = max(1, int(round(total * val_ratio)))

    if train_count + val_count >= total:
        train_count = max(1, total - 2)
        val_count = 1

    test_count = total - train_count - val_count
    if test_count < 1:
        if train_count >= val_count and train_count > 1:
            train_count -= 1
        else:
            val_count -= 1
        test_count = total - train_count - val_count

    return train_count, val_count, test_count


def make_video_splits(
    config: dict,
    *,
    window_features_path: str | Path | None = None,
    output_json: str | Path | None = None,
) -> dict[str, object]:
    paths = resolved_paths(config)
    split_cfg = config["splits"]

    features_file = Path(window_features_path) if window_features_path else paths["expression_window_features"]
    output_file = Path(output_json) if output_json else paths["video_splits_json"]
    ensure_parent(output_file)

    window_df = pd.read_parquet(features_file)
    unique_videos = sorted(window_df["video_id"].astype(str).unique().tolist())
    train_count, val_count, _ = _compute_split_counts(
        len(unique_videos),
        float(split_cfg["train_ratio"]),
        float(split_cfg["val_ratio"]),
    )

    rng = random.Random(int(split_cfg["seed"]))
    shuffled = unique_videos[:]
    rng.shuffle(shuffled)

    split_payload = {
        "seed": int(split_cfg["seed"]),
        "train_ratio": float(split_cfg["train_ratio"]),
        "val_ratio": float(split_cfg["val_ratio"]),
        "test_ratio": float(split_cfg["test_ratio"]),
        "train_videos": shuffled[:train_count],
        "val_videos": shuffled[train_count:train_count + val_count],
        "test_videos": shuffled[train_count + val_count:],
    }
    write_json(output_file, split_payload)
    return split_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Create train/val/test splits by video ID.")
    parser.add_argument("--config", default=None, help="Path to config JSON.")
    parser.add_argument("--window-features", default=None, help="Optional window feature parquet override.")
    parser.add_argument("--output", default=None, help="Optional split JSON override.")
    args = parser.parse_args()

    config = load_config(args.config)
    make_video_splits(
        config,
        window_features_path=args.window_features,
        output_json=args.output,
    )


if __name__ == "__main__":
    main()
