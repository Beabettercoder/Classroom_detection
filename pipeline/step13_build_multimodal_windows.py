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


def _parse_label(value: object) -> int | None:
    if pd.isna(value):
        return None
    if isinstance(value, str):
        value = value.strip()
        if value == "":
            return None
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

    required = {"video_id", "track_id", "start_sec", "end_sec", "label"}
    missing = required.difference(working.columns)
    if missing:
        missing_text = ", ".join(sorted(missing))
        raise ValueError(f"Annotation CSV is missing required columns: {missing_text}")
    return working


def _prefixed_columns(frame_df: pd.DataFrame, prefix: str) -> list[str]:
    columns = [column for column in frame_df.columns if column.startswith(prefix)]
    if not columns:
        raise ValueError(f"No columns found with prefix '{prefix}'.")
    return sorted(columns)


def _aggregate_expression(window_df: pd.DataFrame, feature_columns: list[str]) -> dict[str, float]:
    record: dict[str, float] = {}
    mean_values = window_df[feature_columns].mean(axis=0)
    std_values = window_df[feature_columns].std(axis=0, ddof=0).fillna(0.0)
    for feature_name in feature_columns:
        suffix = feature_name.split("_", maxsplit=1)[1]
        record[f"expr_mean_{suffix}"] = float(mean_values[feature_name])
        record[f"expr_std_{suffix}"] = float(std_values[feature_name])
    return record


def _aggregate_pose(window_df: pd.DataFrame) -> dict[str, float]:
    record: dict[str, float] = {}
    for feature_name in ["pose_pitch", "pose_yaw", "pose_roll"]:
        values = window_df[feature_name].astype(float)
        record[f"{feature_name}_mean"] = float(values.mean())
        record[f"{feature_name}_std"] = float(values.std(ddof=0) if len(values) > 1 else 0.0)
        record[f"{feature_name}_maxabs"] = float(values.abs().max())
    record["pose_reprojection_error_mean"] = float(window_df["pose_reprojection_error"].astype(float).mean())
    return record


def _count_blinks(
    mean_ear: pd.Series,
    timestamps: pd.Series,
    *,
    threshold: float,
    min_closed_frames: int,
    window_seconds: float,
) -> dict[str, float]:
    values = mean_ear.astype(float).tolist()
    closed = [value < threshold for value in values]
    if len(timestamps) > 1:
        diffs = timestamps.diff().dropna()
        approx_dt = float(diffs.median()) if not diffs.empty else window_seconds / max(len(values), 1)
    else:
        approx_dt = window_seconds / max(len(values), 1)

    blink_count = 0
    longest_close_frames = 0
    current_close = 0
    for is_closed in closed:
        if is_closed:
            current_close += 1
            longest_close_frames = max(longest_close_frames, current_close)
        else:
            if current_close >= min_closed_frames:
                blink_count += 1
            current_close = 0
    if current_close >= min_closed_frames:
        blink_count += 1
    longest_close_duration = float(longest_close_frames * approx_dt)
    blink_rate = float(blink_count / max(window_seconds, 1e-6))
    return {
        "eye_blink_count": float(blink_count),
        "eye_blink_rate": blink_rate,
        "eye_longest_close_duration": longest_close_duration,
    }


def _aggregate_eye(window_df: pd.DataFrame, config: dict) -> dict[str, float]:
    record: dict[str, float] = {}
    for feature_name in ["eye_left_ear", "eye_right_ear", "eye_mean_ear", "eye_ear_gap"]:
        values = window_df[feature_name].astype(float)
        record[f"{feature_name}_mean"] = float(values.mean())
        record[f"{feature_name}_std"] = float(values.std(ddof=0) if len(values) > 1 else 0.0)
        record[f"{feature_name}_min"] = float(values.min())
        record[f"{feature_name}_max"] = float(values.max())

    blink_stats = _count_blinks(
        window_df["eye_mean_ear"],
        window_df["timestamp_sec"],
        threshold=float(config["eye_motion"]["ear_threshold"]),
        min_closed_frames=int(config["eye_motion"]["min_closed_frames"]),
        window_seconds=float(config["windowing"]["window_seconds"]),
    )
    record.update(blink_stats)
    return record


def build_multimodal_window_features(
    config: dict,
    *,
    expression_features_path: str | Path | None = None,
    head_pose_features_path: str | Path | None = None,
    eye_motion_features_path: str | Path | None = None,
    annotation_csv: str | Path | None = None,
    output_path: str | Path | None = None,
    audit_csv: str | Path | None = None,
) -> pd.DataFrame:
    paths = resolved_paths(config)
    expression_file = Path(expression_features_path) if expression_features_path else paths["phase2_expression_features"]
    head_pose_file = Path(head_pose_features_path) if head_pose_features_path else paths["head_pose_features_path"]
    eye_motion_file = Path(eye_motion_features_path) if eye_motion_features_path else paths["eye_motion_features_path"]
    annotation_file = Path(annotation_csv) if annotation_csv else paths["phase2_annotations_csv"]
    output_file = Path(output_path) if output_path else paths["multimodal_window_features_path"]
    audit_file = Path(audit_csv) if audit_csv else paths["multimodal_window_audit_csv"]

    ensure_parent(output_file)
    ensure_parent(audit_file)

    expr_df = pd.read_parquet(expression_file)
    pose_df = pd.read_parquet(head_pose_file)
    eye_df = pd.read_parquet(eye_motion_file)
    annotation_df = _normalize_annotations(pd.read_csv(annotation_file))
    expr_columns = _prefixed_columns(expr_df, "expr_")
    min_frames = int(config["windowing"]["min_frames_per_window"])

    windows: list[dict[str, object]] = []
    audits: list[dict[str, object]] = []
    for annotation in annotation_df.to_dict("records"):
        sample_id = str(annotation["sample_id"]) if "sample_id" in annotation else ""
        video_id = str(annotation["video_id"])
        track_id = int(annotation["track_id"])
        start_sec = float(annotation["start_sec"])
        end_sec = float(annotation["end_sec"])
        label = _parse_label(annotation.get("label"))

        expr_window = expr_df[
            (expr_df["video_id"] == video_id)
            & (expr_df["track_id"] == track_id)
            & (expr_df["timestamp_sec"] >= start_sec)
            & (expr_df["timestamp_sec"] < end_sec)
        ].copy()
        pose_window = pose_df[
            (pose_df["video_id"] == video_id)
            & (pose_df["track_id"] == track_id)
            & (pose_df["timestamp_sec"] >= start_sec)
            & (pose_df["timestamp_sec"] < end_sec)
        ].copy()
        eye_window = eye_df[
            (eye_df["video_id"] == video_id)
            & (eye_df["track_id"] == track_id)
            & (eye_df["timestamp_sec"] >= start_sec)
            & (eye_df["timestamp_sec"] < end_sec)
        ].copy()

        audit_row = {
            "sample_id": sample_id,
            "video_id": video_id,
            "track_id": track_id,
            "start_sec": round(start_sec, 6),
            "end_sec": round(end_sec, 6),
            "label": -1 if label is None else int(label),
            "expr_frame_count": int(len(expr_window)),
            "pose_frame_count": int(len(pose_window)),
            "eye_frame_count": int(len(eye_window)),
            "accepted": 0,
            "reason": "",
        }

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
        if len(expr_window) < min_frames or len(pose_window) < min_frames or len(eye_window) < min_frames:
            audit_row["reason"] = "insufficient_frames"
            audits.append(audit_row)
            continue

        record: dict[str, object] = {
            "sample_id": sample_id,
            "video_id": video_id,
            "track_id": track_id,
            "start_sec": round(start_sec, 6),
            "end_sec": round(end_sec, 6),
            "label": int(label),
            "expr_frame_count": int(len(expr_window)),
            "pose_frame_count": int(len(pose_window)),
            "eye_frame_count": int(len(eye_window)),
        }
        record.update(_aggregate_expression(expr_window, expr_columns))
        record.update(_aggregate_pose(pose_window))
        record.update(_aggregate_eye(eye_window, config))

        windows.append(record)
        audit_row["accepted"] = 1
        audits.append(audit_row)

    window_df = pd.DataFrame(windows)
    audit_df = pd.DataFrame(audits)
    if window_df.empty:
        raise ValueError("No multimodal windows were built. Check landmarks, labels, and frame coverage.")

    window_df = window_df.sort_values(["video_id", "track_id", "start_sec", "end_sec"]).reset_index(drop=True)
    audit_df = audit_df.sort_values(["video_id", "track_id", "start_sec", "end_sec"]).reset_index(drop=True)
    window_df.to_parquet(output_file, index=False)
    audit_df.to_csv(audit_file, index=False, encoding="utf-8")
    return window_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Build multimodal 3-second windows for Phase 2.")
    parser.add_argument("--config", default=None, help="Path to config JSON.")
    parser.add_argument("--expression-features", default=None, help="Optional expression frame feature parquet override.")
    parser.add_argument("--head-pose-features", default=None, help="Optional head pose parquet override.")
    parser.add_argument("--eye-motion-features", default=None, help="Optional eye motion parquet override.")
    parser.add_argument("--annotations", default=None, help="Optional annotation CSV override.")
    parser.add_argument("--output", default=None, help="Optional multimodal window parquet override.")
    parser.add_argument("--audit-csv", default=None, help="Optional audit CSV override.")
    args = parser.parse_args()

    config = load_config(args.config)
    build_multimodal_window_features(
        config,
        expression_features_path=args.expression_features,
        head_pose_features_path=args.head_pose_features,
        eye_motion_features_path=args.eye_motion_features,
        annotation_csv=args.annotations,
        output_path=args.output,
        audit_csv=args.audit_csv,
    )


if __name__ == "__main__":
    main()
