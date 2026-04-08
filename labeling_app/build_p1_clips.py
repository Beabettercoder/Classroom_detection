from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.config import load_config, resolved_paths
from utils.io import ensure_dir, ensure_parent, relative_to_root


DEFAULT_INPUT_ANNOTATIONS = PROJECT_ROOT / "data" / "annotations" / "window_labels_backup_before_auto_p1.csv"
DEFAULT_DETECTIONS = PROJECT_ROOT / "data" / "processed" / "mtcnn_detections_keep.csv"
DEFAULT_CLIPS_DIR = PROJECT_ROOT / "data" / "clips" / "p1_head_crops"
DEFAULT_MANIFEST = PROJECT_ROOT / "data" / "annotations" / "p1_clip_manifest.csv"

REQUIRED_QUEUE_COLUMNS = {
    "video_id",
    "track_id",
    "start_sec",
    "end_sec",
    "window_uid",
    "queue_priority",
}
REQUIRED_DETECTION_COLUMNS = {
    "video_id",
    "track_id",
    "timestamp_sec",
    "frame_path",
    "bbox_width",
    "bbox_height",
    "bbox_center_x",
    "bbox_center_y",
    "face_score",
    "accepted",
}


@dataclass(frozen=True)
class SampleSpec:
    sample_id: str
    video_id: str
    track_id: int
    start_time: float
    end_time: float


def _resolve_project_path(value: object) -> Path:
    path = Path(str(value))
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def _validate_queue_df(queue_df: pd.DataFrame) -> pd.DataFrame:
    missing = REQUIRED_QUEUE_COLUMNS.difference(queue_df.columns)
    if missing:
        missing_list = ", ".join(sorted(missing))
        raise ValueError(f"Queue CSV is missing required columns: {missing_list}")

    working = queue_df.copy()
    working["queue_priority"] = working["queue_priority"].fillna("").astype(str)
    working = working[working["queue_priority"] == "P1"].copy()
    if working.empty:
        raise ValueError("No P1 rows were found in the input annotations CSV.")

    working["track_id"] = pd.to_numeric(working["track_id"], errors="raise").astype(int)
    working["start_sec"] = pd.to_numeric(working["start_sec"], errors="raise").astype(float)
    working["end_sec"] = pd.to_numeric(working["end_sec"], errors="raise").astype(float)
    working["window_uid"] = working["window_uid"].astype(str)
    return working.reset_index(drop=True)


def _validate_detections_df(detections_df: pd.DataFrame) -> pd.DataFrame:
    missing = REQUIRED_DETECTION_COLUMNS.difference(detections_df.columns)
    if missing:
        missing_list = ", ".join(sorted(missing))
        raise ValueError(f"Detections CSV is missing required columns: {missing_list}")

    working = detections_df.copy()
    working["accepted"] = pd.to_numeric(working["accepted"], errors="coerce").fillna(0).astype(int)
    working = working[working["accepted"] == 1].copy()
    if working.empty:
        raise ValueError("No accepted detections were found in the detections CSV.")

    working["track_id"] = pd.to_numeric(working["track_id"], errors="raise").astype(int)
    working["timestamp_sec"] = pd.to_numeric(working["timestamp_sec"], errors="raise").astype(float)
    working["bbox_width"] = pd.to_numeric(working["bbox_width"], errors="raise").astype(float)
    working["bbox_height"] = pd.to_numeric(working["bbox_height"], errors="raise").astype(float)
    working["bbox_center_x"] = pd.to_numeric(working["bbox_center_x"], errors="raise").astype(float)
    working["bbox_center_y"] = pd.to_numeric(working["bbox_center_y"], errors="raise").astype(float)
    working["face_score"] = pd.to_numeric(working["face_score"], errors="coerce").fillna(0.0).astype(float)
    working["frame_path"] = working["frame_path"].astype(str)

    if "frame_id" in working.columns:
        working = working.sort_values(["video_id", "track_id", "frame_id", "face_score"], ascending=[True, True, True, False])
        working = working.drop_duplicates(["video_id", "track_id", "frame_id"], keep="first")
    else:
        working = working.sort_values(["video_id", "track_id", "timestamp_sec", "face_score"], ascending=[True, True, True, False])
        working = working.drop_duplicates(["video_id", "track_id", "timestamp_sec"], keep="first")

    working = working.sort_values(["video_id", "track_id", "timestamp_sec"]).reset_index(drop=True)
    return working


def _build_samples(queue_df: pd.DataFrame) -> list[SampleSpec]:
    return [
        SampleSpec(
            sample_id=str(row["window_uid"]),
            video_id=str(row["video_id"]),
            track_id=int(row["track_id"]),
            start_time=float(row["start_sec"]),
            end_time=float(row["end_sec"]),
        )
        for row in queue_df.to_dict("records")
    ]


def _moving_average(values: np.ndarray, window_size: int = 3) -> np.ndarray:
    if values.size == 0 or window_size <= 1:
        return values
    pad = window_size // 2
    padded = np.pad(values, (pad, pad), mode="edge")
    kernel = np.ones(window_size, dtype=np.float32) / float(window_size)
    return np.convolve(padded, kernel, mode="valid")


def _nearest_indices(sorted_times: np.ndarray, target_times: np.ndarray) -> np.ndarray:
    insert_positions = np.searchsorted(sorted_times, target_times, side="left")
    insert_positions = np.clip(insert_positions, 0, len(sorted_times) - 1)
    previous_positions = np.clip(insert_positions - 1, 0, len(sorted_times) - 1)
    next_positions = insert_positions

    previous_dist = np.abs(sorted_times[previous_positions] - target_times)
    next_dist = np.abs(sorted_times[next_positions] - target_times)
    use_previous = previous_dist <= next_dist
    return np.where(use_previous, previous_positions, next_positions)


def _crop_square_with_padding(
    frame_bgr: np.ndarray,
    *,
    center_x: float,
    center_y: float,
    crop_size: int,
    output_size: int,
) -> np.ndarray:
    crop_size = max(int(crop_size), 1)
    half = crop_size / 2.0
    x1 = int(round(center_x - half))
    y1 = int(round(center_y - half))
    x2 = x1 + crop_size
    y2 = y1 + crop_size

    canvas = np.zeros((crop_size, crop_size, 3), dtype=np.uint8)

    src_x1 = max(x1, 0)
    src_y1 = max(y1, 0)
    src_x2 = min(x2, frame_bgr.shape[1])
    src_y2 = min(y2, frame_bgr.shape[0])

    dst_x1 = src_x1 - x1
    dst_y1 = src_y1 - y1
    dst_x2 = dst_x1 + max(src_x2 - src_x1, 0)
    dst_y2 = dst_y1 + max(src_y2 - src_y1, 0)

    if src_x2 > src_x1 and src_y2 > src_y1:
        canvas[dst_y1:dst_y2, dst_x1:dst_x2] = frame_bgr[src_y1:src_y2, src_x1:src_x2]

    if crop_size != output_size:
        return cv2.resize(canvas, (output_size, output_size), interpolation=cv2.INTER_AREA)
    return canvas


def _load_frame(frame_path: Path, frame_cache: dict[Path, np.ndarray]) -> np.ndarray:
    cached = frame_cache.get(frame_path)
    if cached is not None:
        return cached

    frame = cv2.imread(str(frame_path))
    if frame is None:
        raise FileNotFoundError(f"Cannot read frame image: {frame_path}")

    frame_cache[frame_path] = frame
    return frame


def _build_track_lookup(detections_df: pd.DataFrame) -> dict[tuple[str, int], pd.DataFrame]:
    return {
        (str(video_id), int(track_id)): group.reset_index(drop=True)
        for (video_id, track_id), group in detections_df.groupby(["video_id", "track_id"], sort=False)
    }


def _write_clip(
    sample: SampleSpec,
    track_df: pd.DataFrame,
    *,
    output_path: Path,
    clip_fps: float,
    output_size: int,
    max_missing_gap_sec: float,
) -> tuple[int, int]:
    target_times = np.array(
        [sample.start_time + (index / clip_fps) for index in range(int(round((sample.end_time - sample.start_time) * clip_fps)))],
        dtype=np.float32,
    )
    if target_times.size == 0:
        raise ValueError(f"Sample {sample.sample_id} produced no target times.")

    times = track_df["timestamp_sec"].to_numpy(dtype=np.float32)
    nearest_positions = _nearest_indices(times, target_times)
    nearest_rows = track_df.iloc[nearest_positions].reset_index(drop=True)

    time_deltas = np.abs(nearest_rows["timestamp_sec"].to_numpy(dtype=np.float32) - target_times)
    missing_count = int(np.sum(time_deltas > float(max_missing_gap_sec)))

    window_rows = track_df[
        (track_df["timestamp_sec"] >= sample.start_time - 1e-6)
        & (track_df["timestamp_sec"] <= sample.end_time + 1e-6)
    ].copy()
    if window_rows.empty:
        window_rows = track_df.copy()

    crop_extent = float(
        max(
            np.median(window_rows["bbox_width"].to_numpy(dtype=np.float32)),
            np.median(window_rows["bbox_height"].to_numpy(dtype=np.float32)),
        )
    ) * 1.8
    crop_size = max(int(round(crop_extent)), 64)

    smoothed_center_x = _moving_average(nearest_rows["bbox_center_x"].to_numpy(dtype=np.float32), window_size=3)
    smoothed_center_y = _moving_average(nearest_rows["bbox_center_y"].to_numpy(dtype=np.float32), window_size=3)

    ensure_parent(output_path)
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(clip_fps),
        (int(output_size), int(output_size)),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open video writer for: {output_path}")

    frame_cache: dict[Path, np.ndarray] = {}
    try:
        for frame_index, row in nearest_rows.iterrows():
            frame_path = _resolve_project_path(row["frame_path"])
            frame_bgr = _load_frame(frame_path, frame_cache)
            cropped = _crop_square_with_padding(
                frame_bgr,
                center_x=float(smoothed_center_x[frame_index]),
                center_y=float(smoothed_center_y[frame_index]),
                crop_size=crop_size,
                output_size=output_size,
            )
            writer.write(cropped)
    finally:
        writer.release()

    return int(target_times.size), missing_count


def build_label_clips(
    config: dict,
    *,
    input_annotations_csv: str | Path | None = None,
    detections_csv: str | Path | None = None,
    output_clips_dir: str | Path | None = None,
    output_manifest_csv: str | Path | None = None,
    output_size: int = 320,
    clip_fps: float = 10.0,
    max_missing_gap_sec: float = 0.2,
    overwrite: bool = False,
    limit: int | None = None,
) -> pd.DataFrame:
    root = Path(config["_project_root"])
    paths = resolved_paths(config)

    annotations_path = _resolve_project_path(input_annotations_csv) if input_annotations_csv else DEFAULT_INPUT_ANNOTATIONS
    detections_path = _resolve_project_path(detections_csv) if detections_csv else (DEFAULT_DETECTIONS if DEFAULT_DETECTIONS.exists() else paths["detections_csv"])
    clips_dir = _resolve_project_path(output_clips_dir) if output_clips_dir else DEFAULT_CLIPS_DIR
    manifest_path = _resolve_project_path(output_manifest_csv) if output_manifest_csv else DEFAULT_MANIFEST

    ensure_dir(clips_dir)
    ensure_parent(manifest_path)

    queue_df = _validate_queue_df(pd.read_csv(annotations_path))
    detections_df = _validate_detections_df(pd.read_csv(detections_path, low_memory=False))
    samples = _build_samples(queue_df)
    if limit is not None:
        samples = samples[: int(limit)]
    if not samples:
        raise ValueError("No samples are available for clip generation.")

    track_lookup = _build_track_lookup(detections_df)
    manifest_rows: list[dict[str, object]] = []

    for sample in tqdm(samples, desc="Build P1 clips"):
        track_key = (sample.video_id, sample.track_id)
        track_df = track_lookup.get(track_key)
        if track_df is None or track_df.empty:
            raise ValueError(f"No accepted detections found for sample: {sample.sample_id}")

        clip_path = clips_dir / f"{sample.sample_id}.mp4"
        num_frames = int(round((sample.end_time - sample.start_time) * clip_fps))
        missing_count = -1
        if clip_path.exists() and not overwrite:
            capture = cv2.VideoCapture(str(clip_path))
            existing_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            capture.release()
            if existing_frames > 0:
                num_frames = existing_frames
                target_times = np.array(
                    [sample.start_time + (index / clip_fps) for index in range(existing_frames)],
                    dtype=np.float32,
                )
                times = track_df["timestamp_sec"].to_numpy(dtype=np.float32)
                nearest_positions = _nearest_indices(times, target_times)
                nearest_rows = track_df.iloc[nearest_positions].reset_index(drop=True)
                time_deltas = np.abs(nearest_rows["timestamp_sec"].to_numpy(dtype=np.float32) - target_times)
                missing_count = int(np.sum(time_deltas > float(max_missing_gap_sec)))
            else:
                num_frames, missing_count = _write_clip(
                    sample,
                    track_df,
                    output_path=clip_path,
                    clip_fps=clip_fps,
                    output_size=output_size,
                    max_missing_gap_sec=max_missing_gap_sec,
                )
        else:
            num_frames, missing_count = _write_clip(
                sample,
                track_df,
                output_path=clip_path,
                clip_fps=clip_fps,
                output_size=output_size,
                max_missing_gap_sec=max_missing_gap_sec,
            )

        manifest_rows.append(
            {
                "sample_id": sample.sample_id,
                "video_id": sample.video_id,
                "track_id": sample.track_id,
                "start_time": round(sample.start_time, 3),
                "end_time": round(sample.end_time, 3),
                "video_path": relative_to_root(clip_path, root),
                "num_frames": int(num_frames),
                "missing_count": int(missing_count),
            }
        )

    manifest_df = pd.DataFrame(manifest_rows).reset_index(drop=True)
    manifest_df.to_csv(manifest_path, index=False, encoding="utf-8")
    return manifest_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 3-second P1 head-crop mp4 clips and a manifest CSV.")
    parser.add_argument("--config", default=None, help="Path to config JSON.")
    parser.add_argument("--input-annotations", default=None, help="Input queue CSV. Default is window_labels_backup_before_auto_p1.csv.")
    parser.add_argument("--detections-csv", default=None, help="Accepted detections CSV. Default is mtcnn_detections_keep.csv when present.")
    parser.add_argument("--output-clips-dir", default=None, help="Output directory for generated mp4 clips.")
    parser.add_argument("--output-manifest", default=None, help="Output manifest CSV path.")
    parser.add_argument("--output-size", type=int, default=320, help="Square clip size in pixels.")
    parser.add_argument("--clip-fps", type=float, default=10.0, help="Output clip FPS.")
    parser.add_argument("--max-missing-gap-sec", type=float, default=0.2, help="If nearest detection is farther than this threshold, count it as missing.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing clips instead of reusing them.")
    parser.add_argument("--limit", type=int, default=None, help="Optional sample limit for smoke tests.")
    args = parser.parse_args()

    config = load_config(args.config)
    build_label_clips(
        config,
        input_annotations_csv=args.input_annotations,
        detections_csv=args.detections_csv,
        output_clips_dir=args.output_clips_dir,
        output_manifest_csv=args.output_manifest,
        output_size=int(args.output_size),
        clip_fps=float(args.clip_fps),
        max_missing_gap_sec=float(args.max_missing_gap_sec),
        overwrite=bool(args.overwrite),
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
