from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from facenet_pytorch import MTCNN
from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.config import load_config, resolved_paths
from utils.io import ensure_dir, ensure_parent, relative_to_root


BASE_TEMPLATE_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041]
    ],
    dtype=np.float32
)


def _face_geometry(box: np.ndarray) -> tuple[float, float, float, float, float]:
    width = float(max(box[2] - box[0], 0.0))
    height = float(max(box[3] - box[1], 0.0))
    area = width * height
    center_x = float((box[0] + box[2]) / 2.0)
    center_y = float((box[1] + box[3]) / 2.0)
    return width, height, area, center_x, center_y


def _select_faces(
    boxes: np.ndarray,
    probs: np.ndarray,
    landmarks: np.ndarray,
    score_threshold: float,
    selection: str,
    min_bbox_size: float,
    max_faces_per_frame: int
) -> tuple[list[dict[str, object]], int, int]:
    valid: list[dict[str, object]] = []
    for index in range(len(boxes)):
        score = float(probs[index])
        if np.isnan(score):
            continue
        if score < score_threshold:
            continue
        box = boxes[index]
        width, height, area, center_x, center_y = _face_geometry(box)
        if width < min_bbox_size or height < min_bbox_size:
            continue
        valid.append(
            {
                "source_index": index,
                "box": box,
                "score": score,
                "landmarks": landmarks[index],
                "bbox_width": width,
                "bbox_height": height,
                "bbox_area": area,
                "bbox_center_x": center_x,
                "bbox_center_y": center_y,
            }
        )

    if not valid:
        return [], len(boxes), 0

    selection_mode = str(selection).lower()
    if selection_mode == "largest":
        selected = sorted(valid, key=lambda item: (-float(item["bbox_area"]), -float(item["score"])))[:1]
    elif selection_mode in {"highest_score", "score"}:
        selected = sorted(valid, key=lambda item: (-float(item["score"]), -float(item["bbox_area"])))[:1]
    elif selection_mode == "all":
        selected = sorted(
            valid,
            key=lambda item: (
                float(item["bbox_center_x"]),
                float(item["bbox_center_y"]),
                -float(item["bbox_area"]),
            ),
        )
        if max_faces_per_frame > 0:
            selected = selected[:max_faces_per_frame]
    else:
        raise ValueError(f"Unsupported mtcnn.selection value: {selection}")

    return selected, len(boxes), len(valid)


def _assign_track_ids(
    selected_faces: list[dict[str, object]],
    active_tracks: dict[int, dict[str, object]],
    *,
    sampled_frame_index: int,
    max_distance: float,
    max_frame_gap: int,
    next_track_id: int,
) -> tuple[list[dict[str, object]], dict[int, dict[str, object]], int]:
    live_tracks = {
        track_id: state
        for track_id, state in active_tracks.items()
        if sampled_frame_index - int(state["last_frame_index"]) <= max_frame_gap
    }

    candidate_matches: list[tuple[float, int, int]] = []
    for face_index, face in enumerate(selected_faces):
        face_center_x = float(face["bbox_center_x"])
        face_center_y = float(face["bbox_center_y"])
        for track_id, state in live_tracks.items():
            distance = float(
                np.hypot(
                    face_center_x - float(state["bbox_center_x"]),
                    face_center_y - float(state["bbox_center_y"]),
                )
            )
            if distance <= max_distance:
                candidate_matches.append((distance, face_index, track_id))

    candidate_matches.sort(key=lambda item: item[0])
    face_assignments: dict[int, dict[str, object]] = {}
    matched_faces: set[int] = set()
    matched_tracks: set[int] = set()

    for distance, face_index, track_id in candidate_matches:
        if face_index in matched_faces or track_id in matched_tracks:
            continue
        track_state = live_tracks[track_id]
        face_assignments[face_index] = {
            "track_id": int(track_id),
            "track_status": "matched",
            "track_match_distance": round(distance, 3),
            "track_gap_frames": int(sampled_frame_index - int(track_state["last_frame_index"])),
        }
        matched_faces.add(face_index)
        matched_tracks.add(track_id)

    updated_tracks = dict(live_tracks)
    for face_index, face in enumerate(selected_faces):
        if face_index not in face_assignments:
            face_assignments[face_index] = {
                "track_id": int(next_track_id),
                "track_status": "new",
                "track_match_distance": -1.0,
                "track_gap_frames": 0,
            }
            next_track_id += 1

        assignment = face_assignments[face_index]
        track_id = int(assignment["track_id"])
        updated_tracks[track_id] = {
            "bbox_center_x": float(face["bbox_center_x"]),
            "bbox_center_y": float(face["bbox_center_y"]),
            "last_frame_index": int(sampled_frame_index),
        }
        face.update(assignment)

    return selected_faces, updated_tracks, next_track_id


def _align_face(image_bgr: np.ndarray, landmarks: np.ndarray, image_size: int) -> np.ndarray | None:
    scale = image_size / 112.0
    template = BASE_TEMPLATE_112 * scale
    transform, _ = cv2.estimateAffinePartial2D(
        landmarks.astype(np.float32),
        template,
        method=cv2.LMEDS
    )
    if transform is None:
        return None
    return cv2.warpAffine(
        image_bgr,
        transform,
        (image_size, image_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101
    )


def _failure_row(
    row: dict[str, object],
    *,
    reason: str,
    selection_mode: str,
    detected_face_count: int = 0,
    valid_face_count: int = 0,
    face_index: int = -1,
    face_path: str = "",
) -> dict[str, object]:
    payload = dict(row)
    payload.update(
        {
            "selection_mode": selection_mode,
            "detected_face_count": int(detected_face_count),
            "valid_face_count": int(valid_face_count),
            "face_index": int(face_index),
            "face_tag": "",
            "track_id": -1,
            "track_status": "",
            "track_match_distance": -1.0,
            "track_gap_frames": -1,
            "accepted": 0,
            "failure_reason": reason,
            "face_path": face_path,
        }
    )
    return payload


def run_mtcnn_alignment(
    config: dict,
    *,
    frame_manifest_path: str | Path | None = None,
    output_faces_dir: str | Path | None = None,
    detections_csv: str | Path | None = None
) -> pd.DataFrame:
    root = Path(config["_project_root"])
    paths = resolved_paths(config)
    mtcnn_cfg = config["mtcnn"]
    selection_mode = str(mtcnn_cfg.get("selection", "largest")).lower()
    min_bbox_size = float(mtcnn_cfg.get("min_bbox_size", mtcnn_cfg["min_face_size"]))
    max_faces_per_frame = int(mtcnn_cfg.get("max_faces_per_frame", 0))
    track_faces = bool(mtcnn_cfg.get("track_faces", selection_mode == "all"))
    track_max_distance = float(mtcnn_cfg.get("track_max_distance", 180.0))
    track_max_frame_gap = int(mtcnn_cfg.get("track_max_frame_gap", 8))

    frame_manifest = Path(frame_manifest_path) if frame_manifest_path else paths["frame_manifest"]
    face_root = Path(output_faces_dir) if output_faces_dir else paths["mtcnn_faces_dir"]
    detections_path = Path(detections_csv) if detections_csv else paths["detections_csv"]

    ensure_dir(face_root)
    ensure_parent(detections_path)

    frame_df = pd.read_csv(frame_manifest)
    detector = MTCNN(
        image_size=int(mtcnn_cfg["image_size"]),
        min_face_size=int(mtcnn_cfg["min_face_size"]),
        keep_all=bool(mtcnn_cfg["keep_all"]),
        post_process=False,
        device=mtcnn_cfg["device"]
    )

    rows: list[dict[str, object]] = []
    current_video_id = ""
    active_tracks: dict[int, dict[str, object]] = {}
    next_track_id = 0
    sampled_frame_index = -1
    for row in tqdm(frame_df.to_dict("records"), desc="MTCNN detect+align"):
        video_id = str(row["video_id"])
        if video_id != current_video_id:
            current_video_id = video_id
            active_tracks = {}
            next_track_id = 0
            sampled_frame_index = 0
        else:
            sampled_frame_index += 1

        frame_path = root / row["frame_path"]
        image_bgr = cv2.imread(str(frame_path))
        if image_bgr is None:
            rows.append(_failure_row(row, reason="frame_read_failed", selection_mode=selection_mode))
            continue

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        boxes, probs, landmarks = detector.detect(Image.fromarray(image_rgb), landmarks=True)

        if boxes is None or probs is None or landmarks is None:
            rows.append(_failure_row(row, reason="no_face", selection_mode=selection_mode))
            continue

        selected_faces, detected_face_count, valid_face_count = _select_faces(
            boxes,
            probs,
            landmarks,
            float(mtcnn_cfg["score_threshold"]),
            selection_mode,
            min_bbox_size,
            max_faces_per_frame,
        )
        if not selected_faces:
            rows.append(
                _failure_row(
                    row,
                    reason="below_threshold_or_too_small",
                    selection_mode=selection_mode,
                    detected_face_count=detected_face_count,
                    valid_face_count=valid_face_count,
                )
            )
            continue

        if track_faces:
            selected_faces, active_tracks, next_track_id = _assign_track_ids(
                selected_faces,
                active_tracks,
                sampled_frame_index=sampled_frame_index,
                max_distance=track_max_distance,
                max_frame_gap=track_max_frame_gap,
                next_track_id=next_track_id,
            )
        else:
            for face_index, face in enumerate(selected_faces):
                face.update(
                    {
                        "track_id": int(face_index),
                        "track_status": "disabled",
                        "track_match_distance": -1.0,
                        "track_gap_frames": 0,
                    }
                )

        video_dir = ensure_dir(face_root / row["video_id"])
        for face_index, face in enumerate(selected_faces):
            box = np.asarray(face["box"], dtype=np.float32)
            score = float(face["score"])
            face_landmarks = np.asarray(face["landmarks"], dtype=np.float32)
            aligned = _align_face(image_bgr, face_landmarks, int(mtcnn_cfg["image_size"]))

            use_suffix = selection_mode == "all" or len(selected_faces) > 1
            face_tag = (
                f"{row['frame_id']}_face{face_index:02d}"
                if use_suffix else str(row["frame_id"])
            )

            if aligned is None:
                failure = _failure_row(
                    row,
                    reason="alignment_failed",
                    selection_mode=selection_mode,
                    detected_face_count=detected_face_count,
                    valid_face_count=valid_face_count,
                    face_index=face_index,
                )
                failure.update(
                    {
                        "face_tag": face_tag,
                        "track_id": int(face["track_id"]),
                        "track_status": str(face["track_status"]),
                        "track_match_distance": round(float(face["track_match_distance"]), 3),
                        "track_gap_frames": int(face["track_gap_frames"]),
                        "face_score": round(score, 6),
                        "bbox_x1": round(float(box[0]), 3),
                        "bbox_y1": round(float(box[1]), 3),
                        "bbox_x2": round(float(box[2]), 3),
                        "bbox_y2": round(float(box[3]), 3),
                        "bbox_width": round(float(face["bbox_width"]), 3),
                        "bbox_height": round(float(face["bbox_height"]), 3),
                        "bbox_area": round(float(face["bbox_area"]), 3),
                        "bbox_center_x": round(float(face["bbox_center_x"]), 3),
                        "bbox_center_y": round(float(face["bbox_center_y"]), 3),
                    }
                )
                for point_index, point in enumerate(face_landmarks):
                    failure[f"landmark_{point_index}_x"] = round(float(point[0]), 3)
                    failure[f"landmark_{point_index}_y"] = round(float(point[1]), 3)
                rows.append(failure)
                continue

            face_path = video_dir / f"{face_tag}.jpg"
            cv2.imwrite(str(face_path), aligned)

            result_row = dict(row)
            result_row.update(
                {
                    "selection_mode": selection_mode,
                    "detected_face_count": int(detected_face_count),
                    "valid_face_count": int(valid_face_count),
                    "face_index": int(face_index),
                    "face_tag": face_tag,
                    "track_id": int(face["track_id"]),
                    "track_status": str(face["track_status"]),
                    "track_match_distance": round(float(face["track_match_distance"]), 3),
                    "track_gap_frames": int(face["track_gap_frames"]),
                    "accepted": 1,
                    "failure_reason": "",
                    "face_path": relative_to_root(face_path, root),
                    "face_score": round(score, 6),
                    "bbox_x1": round(float(box[0]), 3),
                    "bbox_y1": round(float(box[1]), 3),
                    "bbox_x2": round(float(box[2]), 3),
                    "bbox_y2": round(float(box[3]), 3),
                    "bbox_width": round(float(face["bbox_width"]), 3),
                    "bbox_height": round(float(face["bbox_height"]), 3),
                    "bbox_area": round(float(face["bbox_area"]), 3),
                    "bbox_center_x": round(float(face["bbox_center_x"]), 3),
                    "bbox_center_y": round(float(face["bbox_center_y"]), 3),
                }
            )
            for point_index, point in enumerate(face_landmarks):
                result_row[f"landmark_{point_index}_x"] = round(float(point[0]), 3)
                result_row[f"landmark_{point_index}_y"] = round(float(point[1]), 3)
            rows.append(result_row)

    detections_df = pd.DataFrame(rows)
    detections_df.to_csv(detections_path, index=False, encoding="utf-8")
    return detections_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect and align faces with MTCNN.")
    parser.add_argument("--config", default=None, help="Path to config JSON.")
    parser.add_argument("--frame-manifest", default=None, help="Optional frame manifest override.")
    parser.add_argument("--output-faces", default=None, help="Optional face output root.")
    parser.add_argument("--detections-csv", default=None, help="Optional detections CSV override.")
    parser.add_argument(
        "--selection",
        default=None,
        choices=["largest", "highest_score", "score", "all"],
        help="Override mtcnn.selection. Use 'all' for multi-person step2.",
    )
    parser.add_argument(
        "--max-faces-per-frame",
        type=int,
        default=None,
        help="Optional cap for the number of saved faces per frame. 0 means no cap.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    if args.selection is not None:
        config["mtcnn"]["selection"] = args.selection
    if args.max_faces_per_frame is not None:
        config["mtcnn"]["max_faces_per_frame"] = int(args.max_faces_per_frame)
    run_mtcnn_alignment(
        config,
        frame_manifest_path=args.frame_manifest,
        output_faces_dir=args.output_faces,
        detections_csv=args.detections_csv
    )


if __name__ == "__main__":
    main()
