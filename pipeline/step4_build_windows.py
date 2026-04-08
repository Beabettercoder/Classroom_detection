from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.config import load_config, resolved_paths
from utils.io import ensure_parent


def _expression_columns(frame_df: pd.DataFrame) -> list[str]:
    columns = [column for column in frame_df.columns if column.startswith("expr_")]
    if not columns:
        raise ValueError("No expression feature columns found.")
    return sorted(columns)


def _parse_label(value: object) -> int | None:
    if pd.isna(value):
        return None
    if isinstance(value, str):
        normalized = value.strip()
        if normalized == "":
            return None
        value = normalized
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _normalize_annotations(annotation_df: pd.DataFrame) -> pd.DataFrame:
    working = annotation_df.copy()
    rename_map: dict[str, str] = {}
    if "start_sec" not in working.columns and "start_time" in working.columns:
        rename_map["start_time"] = "start_sec"
    if "end_sec" not in working.columns and "end_time" in working.columns:
        rename_map["end_time"] = "end_sec"
    if rename_map:
        working = working.rename(columns=rename_map)

    required = {"video_id", "start_sec", "end_sec", "label"}
    missing = required.difference(working.columns)
    if missing:
        missing_text = ", ".join(sorted(missing))
        raise ValueError(f"Annotation CSV is missing required columns: {missing_text}")

    return working


def _aggregate_window(
    window_df: pd.DataFrame,
    feature_columns: list[str],
    *,
    video_id: str,
    start_sec: float,
    end_sec: float,
    label: int | None,
    track_id: int | None = None,
) -> dict[str, object]:
    record: dict[str, object] = {
        "video_id": video_id,
        "start_sec": round(float(start_sec), 6),
        "end_sec": round(float(end_sec), 6),
        "frame_count": int(len(window_df)),
    }
    if track_id is not None:
        record["track_id"] = int(track_id)
    if label is not None:
        record["label"] = int(label)

    mean_values = window_df[feature_columns].mean(axis=0)
    std_values = window_df[feature_columns].std(axis=0, ddof=0).fillna(0.0)
    for feature_name in feature_columns:
        suffix = feature_name.split("_", maxsplit=1)[1]
        record[f"expr_mean_{suffix}"] = float(mean_values[feature_name])
        record[f"expr_std_{suffix}"] = float(std_values[feature_name])
    return record


def build_labelled_window_features(
    config: dict,
    *,
    frame_feature_path: str | Path | None = None,
    annotation_csv: str | Path | None = None,
    output_path: str | Path | None = None,
    audit_csv: str | Path | None = None,
) -> pd.DataFrame:
    paths = resolved_paths(config)
    window_cfg = config["windowing"]

    frame_features_file = Path(frame_feature_path) if frame_feature_path else paths["expression_frame_features"]
    annotation_file = Path(annotation_csv) if annotation_csv else paths["annotations_csv"]
    output_file = Path(output_path) if output_path else paths["expression_window_features"]
    audit_file = Path(audit_csv) if audit_csv else paths["window_feature_audit_csv"]

    ensure_parent(output_file)
    ensure_parent(audit_file)

    frame_df = pd.read_parquet(frame_features_file)
    annotation_df = _normalize_annotations(pd.read_csv(annotation_file))
    feature_columns = _expression_columns(frame_df)
    min_frames = int(window_cfg["min_frames_per_window"])
    has_multi_face_features = int(frame_df.groupby(["video_id", "frame_id"]).size().max()) > 1
    annotation_has_track_id = "track_id" in annotation_df.columns

    if annotation_df.empty:
        raise ValueError("Annotation CSV is empty. Add labelled 3-second windows first.")
    if has_multi_face_features and not annotation_has_track_id:
        raise ValueError(
            "Detected multi-face frame features, but annotations do not include track_id. "
            "Add a track_id column to window_labels.csv before building student-level windows."
        )

    windows: list[dict[str, object]] = []
    audits: list[dict[str, object]] = []
    for annotation in annotation_df.to_dict("records"):
        video_id = str(annotation["video_id"])
        start_sec = float(annotation["start_sec"])
        end_sec = float(annotation["end_sec"])
        label = _parse_label(annotation.get("label"))
        track_id = None
        if annotation_has_track_id and not pd.isna(annotation["track_id"]):
            track_id = int(annotation["track_id"])

        video_frames = frame_df[frame_df["video_id"] == video_id]
        if track_id is not None:
            video_frames = video_frames[video_frames["track_id"] == track_id]
        window_frames = video_frames[
            (video_frames["timestamp_sec"] >= start_sec)
            & (video_frames["timestamp_sec"] < end_sec)
        ]

        audit_row = {
            "video_id": video_id,
            "start_sec": round(start_sec, 6),
            "end_sec": round(end_sec, 6),
            "label": -1 if label is None else int(label),
            "track_id": -1 if track_id is None else int(track_id),
            "frame_count": int(len(window_frames)),
            "accepted": 0,
            "reason": "",
        }
        if "sample_id" in annotation:
            audit_row["sample_id"] = str(annotation["sample_id"])

        if label is None:
            audit_row["reason"] = "missing_label"
            audits.append(audit_row)
            continue
        if label == -1:
            audit_row["reason"] = "skip_label"
            audits.append(audit_row)
            continue
        if label not in (0, 1):
            audit_row["reason"] = "invalid_label"
            audits.append(audit_row)
            continue
        if end_sec <= start_sec:
            audit_row["reason"] = "invalid_window"
            audits.append(audit_row)
            continue
        if len(window_frames) < min_frames:
            audit_row["reason"] = "insufficient_frames"
            audits.append(audit_row)
            continue

        windows.append(
            _aggregate_window(
                window_frames,
                feature_columns,
                video_id=video_id,
                start_sec=start_sec,
                end_sec=end_sec,
                label=label,
                track_id=track_id,
            )
        )
        audit_row["accepted"] = 1
        audits.append(audit_row)

    window_df = pd.DataFrame(windows)
    audit_df = pd.DataFrame(audits)
    window_sort_columns = [
        column_name
        for column_name in ["video_id", "track_id", "start_sec", "end_sec"]
        if column_name in window_df.columns
    ]
    audit_sort_columns = [
        column_name
        for column_name in ["video_id", "track_id", "start_sec", "end_sec"]
        if column_name in audit_df.columns
    ]
    window_df = window_df.sort_values(window_sort_columns).reset_index(drop=True)
    audit_df = audit_df.sort_values(audit_sort_columns).reset_index(drop=True)

    if window_df.empty:
        raise ValueError("No labelled windows were built. Check frame features and labels.")

    window_df.to_parquet(output_file, index=False)
    audit_df.to_csv(audit_file, index=False, encoding="utf-8")
    return window_df


def build_sliding_windows_for_video(
    frame_df: pd.DataFrame,
    *,
    window_seconds: float,
    stride_seconds: float,
    min_frames_per_window: int,
) -> pd.DataFrame:
    if frame_df.empty:
        raise ValueError("Frame feature dataframe is empty.")

    feature_columns = _expression_columns(frame_df)
    ordered_df = frame_df.sort_values(["timestamp_sec", "frame_id"]).reset_index(drop=True)
    video_id = str(ordered_df.iloc[0]["video_id"])
    max_timestamp = float(ordered_df["timestamp_sec"].max())

    windows: list[dict[str, object]] = []
    start_sec = 0.0
    while start_sec <= max_timestamp + 1e-9:
        end_sec = start_sec + window_seconds
        window_frames = ordered_df[
            (ordered_df["timestamp_sec"] >= start_sec)
            & (ordered_df["timestamp_sec"] < end_sec)
        ]
        if len(window_frames) >= min_frames_per_window:
            windows.append(
                _aggregate_window(
                    window_frames,
                    feature_columns,
                    video_id=video_id,
                    start_sec=start_sec,
                    end_sec=end_sec,
                    label=None,
                )
            )
        start_sec += stride_seconds

    if not windows:
        raise ValueError("No sliding windows met the minimum frame requirement.")

    return pd.DataFrame(windows).sort_values(["start_sec", "end_sec"]).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build labelled 3-second expression windows.")
    parser.add_argument("--config", default=None, help="Path to config JSON.")
    parser.add_argument("--frame-features", default=None, help="Optional frame feature parquet override.")
    parser.add_argument("--annotations", default=None, help="Optional annotations CSV override.")
    parser.add_argument("--output", default=None, help="Optional window parquet override.")
    parser.add_argument("--audit-csv", default=None, help="Optional audit CSV override.")
    args = parser.parse_args()

    config = load_config(args.config)
    build_labelled_window_features(
        config,
        frame_feature_path=args.frame_features,
        annotation_csv=args.annotations,
        output_path=args.output,
        audit_csv=args.audit_csv,
    )


if __name__ == "__main__":
    main()
