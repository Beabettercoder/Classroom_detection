from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.config import load_config, resolved_paths
from utils.dlib_landmarks import compute_head_pose_from_landmarks, row_to_landmarks
from utils.io import ensure_parent


def extract_head_pose_features(
    config: dict,
    *,
    landmarks_path: str | Path | None = None,
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    paths = resolved_paths(config)
    landmarks_file = Path(landmarks_path) if landmarks_path else paths["dlib_landmarks_path"]
    output_file = Path(output_path) if output_path else paths["head_pose_features_path"]
    ensure_parent(output_file)

    landmark_df = pd.read_parquet(landmarks_file)
    if landmark_df.empty:
        raise ValueError("Landmark parquet is empty.")

    passthrough_fields = [
        "video_id",
        "frame_id",
        "frame_path",
        "face_path",
        "timestamp_sec",
        "source_frame_index",
        "track_id",
        "face_index",
        "face_tag",
    ]
    results: list[dict[str, object]] = []
    for row in tqdm(landmark_df.to_dict("records"), desc="Head pose"):
        landmarks = row_to_landmarks(row)
        pose = compute_head_pose_from_landmarks(
            landmarks,
            image_width=int(row["image_width"]),
            image_height=int(row["image_height"]),
        )
        record = {}
        for field_name in passthrough_fields:
            if field_name in row:
                record[field_name] = row[field_name]
        record.update(pose)
        results.append(record)

    result_df = pd.DataFrame(results).sort_values(
        ["video_id", "timestamp_sec", "track_id", "face_index", "frame_id"]
    ).reset_index(drop=True)
    result_df.to_parquet(output_file, index=False)
    return result_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract head pose features from Dlib landmarks.")
    parser.add_argument("--config", default=None, help="Path to config JSON.")
    parser.add_argument("--landmarks", default=None, help="Optional Dlib landmark parquet override.")
    parser.add_argument("--output", default=None, help="Optional head pose parquet output override.")
    args = parser.parse_args()

    config = load_config(args.config)
    extract_head_pose_features(
        config,
        landmarks_path=args.landmarks,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
