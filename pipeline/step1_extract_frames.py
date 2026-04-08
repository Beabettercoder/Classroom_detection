from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.config import load_config, resolved_paths
from utils.io import ensure_dir, ensure_parent, list_video_files, relative_to_root


def _validate_blur_kernel(kernel_size: int) -> int:
    if kernel_size < 1:
        raise ValueError("blur_kernel must be positive")
    if kernel_size % 2 == 0:
        return kernel_size + 1
    return kernel_size


def _open_video_capture(video_path: Path) -> cv2.VideoCapture:
    backend_candidates: list[int | None] = [None]
    for backend_name in ("CAP_DSHOW", "CAP_MSMF"):
        backend_value = getattr(cv2, backend_name, None)
        if backend_value is not None:
            backend_candidates.append(int(backend_value))

    attempted_backends: list[str] = []
    for backend in backend_candidates:
        if backend is None:
            capture = cv2.VideoCapture(str(video_path))
            attempted_backends.append("default")
        else:
            capture = cv2.VideoCapture(str(video_path), backend)
            attempted_backends.append(str(backend))

        if capture.isOpened():
            return capture
        capture.release()

    attempted = ", ".join(attempted_backends)
    raise RuntimeError(f"Cannot open video: {video_path}. Tried backends: {attempted}")


def _extract_from_single_video(
    video_path: Path,
    output_root: Path,
    root: Path,
    target_fps: float,
    blur_kernel: int
) -> list[dict[str, object]]:
    capture = _open_video_capture(video_path)

    source_fps = capture.get(cv2.CAP_PROP_FPS) or target_fps
    saved_rows: list[dict[str, object]] = []
    next_sample_time = 0.0
    frame_index = 0
    saved_index = 0
    video_id = video_path.stem
    video_output_dir = ensure_dir(output_root / video_id)

    while True:
        ok, frame = capture.read()
        if not ok:
            break

        timestamp_sec = frame_index / source_fps
        if timestamp_sec + 1e-9 < next_sample_time:
            frame_index += 1
            continue

        frame_name = f"frame_{saved_index:06d}.jpg"
        frame_path = video_output_dir / frame_name
        blurred = cv2.GaussianBlur(frame, (blur_kernel, blur_kernel), 0)
        cv2.imwrite(str(frame_path), blurred)

        saved_rows.append(
            {
                "video_id": video_id,
                "video_path": relative_to_root(video_path, root),
                "frame_id": frame_name[:-4],
                "frame_path": relative_to_root(frame_path, root),
                "source_frame_index": frame_index,
                "timestamp_sec": round(timestamp_sec, 6),
                "source_fps": round(float(source_fps), 6)
            }
        )
        saved_index += 1
        next_sample_time += 1.0 / target_fps
        frame_index += 1

    capture.release()
    return saved_rows


def extract_frames(
    config: dict,
    *,
    video_path: str | Path | None = None,
    output_root: str | Path | None = None,
    manifest_path: str | Path | None = None
) -> pd.DataFrame:
    root = Path(config["_project_root"])
    paths = resolved_paths(config)
    preprocess_cfg = config["preprocess"]

    target_fps = float(preprocess_cfg["target_fps"])
    blur_kernel = _validate_blur_kernel(int(preprocess_cfg["blur_kernel"]))
    frame_root = Path(output_root) if output_root else paths["frames_dir"]
    frame_manifest = Path(manifest_path) if manifest_path else paths["frame_manifest"]

    ensure_dir(frame_root)
    ensure_parent(frame_manifest)

    if video_path:
        video_files = [Path(video_path)]
    else:
        raw_videos_dir = paths["raw_videos_dir"]
        video_files = list_video_files(raw_videos_dir, preprocess_cfg["allowed_extensions"])

    if not video_files:
        raise FileNotFoundError("No videos found for frame extraction.")

    rows: list[dict[str, object]] = []
    for current_video in tqdm(video_files, desc="Frame extraction"):
        rows.extend(
            _extract_from_single_video(
                current_video,
                frame_root,
                root,
                target_fps,
                blur_kernel
            )
        )

    frame_df = pd.DataFrame(rows)
    frame_df.to_csv(frame_manifest, index=False, encoding="utf-8")
    return frame_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract blurred frames at a fixed FPS.")
    parser.add_argument("--config", default=None, help="Path to config JSON.")
    parser.add_argument("--video", default=None, help="Optional single video path.")
    parser.add_argument("--output-root", default=None, help="Optional output root override.")
    parser.add_argument("--manifest", default=None, help="Optional frame manifest override.")
    args = parser.parse_args()

    config = load_config(args.config)
    extract_frames(
        config,
        video_path=args.video,
        output_root=args.output_root,
        manifest_path=args.manifest
    )


if __name__ == "__main__":
    main()
