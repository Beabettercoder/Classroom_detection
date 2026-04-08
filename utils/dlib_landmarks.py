from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm


LEFT_EYE_INDICES = (36, 37, 38, 39, 40, 41)
RIGHT_EYE_INDICES = (42, 43, 44, 45, 46, 47)

HEAD_POSE_MODEL_POINTS = np.array(
    [
        (0.0, 0.0, 0.0),          # Nose tip
        (0.0, -330.0, -65.0),     # Chin
        (-225.0, 170.0, -135.0),  # Left eye left corner
        (225.0, 170.0, -135.0),   # Right eye right corner
        (-150.0, -150.0, -125.0), # Left mouth corner
        (150.0, -150.0, -125.0),  # Right mouth corner
    ],
    dtype=np.float64,
)

HEAD_POSE_LANDMARK_INDICES = (30, 8, 36, 45, 48, 54)


def landmark_column_names() -> list[str]:
    columns: list[str] = []
    for index in range(68):
        columns.append(f"lm_{index:02d}_x")
        columns.append(f"lm_{index:02d}_y")
    return columns


def load_dlib_predictor(predictor_path: str | Path):
    try:
        import dlib  # type: ignore
    except ImportError as exc:  # pragma: no cover - depends on local env
        raise RuntimeError(
            "Dlib is required for Phase 2. Install dlib in the active environment first."
        ) from exc

    predictor_file = Path(predictor_path)
    if not predictor_file.exists():
        raise FileNotFoundError(
            f"Dlib predictor not found: {predictor_file}. "
            "Place shape_predictor_68_face_landmarks.dat under assets/dlib/."
        )
    predictor = dlib.shape_predictor(str(predictor_file))
    return dlib, predictor


def shape_to_array(shape) -> np.ndarray:
    points = np.zeros((68, 2), dtype=np.float64)
    for index in range(68):
        part = shape.part(index)
        points[index] = (float(part.x), float(part.y))
    return points


def row_to_landmarks(row: pd.Series | dict[str, object]) -> np.ndarray:
    if isinstance(row, dict):
        getter = row.get
    else:
        getter = row.__getitem__

    points = np.zeros((68, 2), dtype=np.float64)
    for index in range(68):
        points[index, 0] = float(getter(f"lm_{index:02d}_x"))
        points[index, 1] = float(getter(f"lm_{index:02d}_y"))
    return points


def compute_eye_ear(landmarks: np.ndarray, indices: tuple[int, ...]) -> float:
    eye = landmarks[list(indices)]
    vertical_1 = np.linalg.norm(eye[1] - eye[5])
    vertical_2 = np.linalg.norm(eye[2] - eye[4])
    horizontal = np.linalg.norm(eye[0] - eye[3])
    if horizontal <= 1e-6:
        return 0.0
    return float((vertical_1 + vertical_2) / (2.0 * horizontal))


def compute_eye_features_from_landmarks(landmarks: np.ndarray) -> dict[str, float]:
    left_ear = compute_eye_ear(landmarks, LEFT_EYE_INDICES)
    right_ear = compute_eye_ear(landmarks, RIGHT_EYE_INDICES)
    mean_ear = (left_ear + right_ear) / 2.0
    return {
        "eye_left_ear": float(left_ear),
        "eye_right_ear": float(right_ear),
        "eye_mean_ear": float(mean_ear),
        "eye_ear_gap": float(abs(left_ear - right_ear)),
    }


def compute_head_pose_from_landmarks(
    landmarks: np.ndarray,
    *,
    image_width: int,
    image_height: int,
) -> dict[str, float]:
    image_points = landmarks[list(HEAD_POSE_LANDMARK_INDICES)].astype(np.float64)
    focal_length = float(image_width)
    center = (float(image_width) / 2.0, float(image_height) / 2.0)
    camera_matrix = np.array(
        [
            [focal_length, 0.0, center[0]],
            [0.0, focal_length, center[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)
    success, rotation_vector, translation_vector = cv2.solvePnP(
        HEAD_POSE_MODEL_POINTS,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not success:
        raise RuntimeError("solvePnP failed for current landmark set.")

    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
    projection_matrix = np.hstack((rotation_matrix, translation_vector))
    _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(projection_matrix)
    pitch, yaw, roll = [float(value) for value in euler_angles.flatten()]

    projected_points, _ = cv2.projectPoints(
        HEAD_POSE_MODEL_POINTS,
        rotation_vector,
        translation_vector,
        camera_matrix,
        dist_coeffs,
    )
    projected_points = projected_points.reshape(-1, 2)
    reprojection_error = float(np.mean(np.linalg.norm(projected_points - image_points, axis=1)))
    return {
        "pose_pitch": pitch,
        "pose_yaw": yaw,
        "pose_roll": roll,
        "pose_reprojection_error": reprojection_error,
    }


def build_landmark_dataframes(
    *,
    root: Path,
    detections_df: pd.DataFrame,
    predictor_path: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    accepted_df = detections_df[detections_df["accepted"] == 1].copy()
    if accepted_df.empty:
        raise ValueError("No accepted detections found for Dlib landmark extraction.")

    dlib, predictor = load_dlib_predictor(predictor_path)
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
        "track_status",
        "bbox_x1",
        "bbox_y1",
        "bbox_x2",
        "bbox_y2",
        "bbox_width",
        "bbox_height",
        "bbox_center_x",
        "bbox_center_y",
        "face_score",
    ]

    landmark_rows: list[dict[str, object]] = []
    audit_rows: list[dict[str, object]] = []
    grouped = accepted_df.groupby("frame_path", sort=False)
    for frame_path, frame_group in tqdm(grouped, desc="Dlib landmarks"):
        image_path = root / str(frame_path)
        image = cv2.imread(str(image_path))
        if image is None:
            for row in frame_group.to_dict("records"):
                audit_rows.append(
                    {
                        "video_id": row["video_id"],
                        "frame_id": row["frame_id"],
                        "track_id": row.get("track_id", -1),
                        "face_index": row.get("face_index", -1),
                        "landmarks_ok": 0,
                        "reason": "image_read_failed",
                    }
                )
            continue

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        image_height, image_width = gray.shape[:2]
        for row in frame_group.to_dict("records"):
            try:
                rectangle = dlib.rectangle(
                    int(round(float(row["bbox_x1"]))),
                    int(round(float(row["bbox_y1"]))),
                    int(round(float(row["bbox_x2"]))),
                    int(round(float(row["bbox_y2"]))),
                )
                shape = predictor(gray, rectangle)
                landmarks = shape_to_array(shape)

                record = {
                    "image_width": int(image_width),
                    "image_height": int(image_height),
                    "landmarks_ok": 1,
                }
                for field_name in passthrough_fields:
                    if field_name in row and not pd.isna(row[field_name]):
                        record[field_name] = row[field_name]
                for index, (x_coord, y_coord) in enumerate(landmarks):
                    record[f"lm_{index:02d}_x"] = float(x_coord)
                    record[f"lm_{index:02d}_y"] = float(y_coord)
                landmark_rows.append(record)
                audit_rows.append(
                    {
                        "video_id": row["video_id"],
                        "frame_id": row["frame_id"],
                        "track_id": row.get("track_id", -1),
                        "face_index": row.get("face_index", -1),
                        "landmarks_ok": 1,
                        "reason": "",
                    }
                )
            except Exception as exc:  # pragma: no cover - depends on input quality
                audit_rows.append(
                    {
                        "video_id": row["video_id"],
                        "frame_id": row["frame_id"],
                        "track_id": row.get("track_id", -1),
                        "face_index": row.get("face_index", -1),
                        "landmarks_ok": 0,
                        "reason": str(exc)[:200],
                    }
                )

    landmark_df = pd.DataFrame(landmark_rows)
    audit_df = pd.DataFrame(audit_rows)
    if landmark_df.empty:
        raise ValueError("Dlib landmark extraction produced no usable rows.")
    sort_columns = [
        column_name
        for column_name in ["video_id", "timestamp_sec", "track_id", "face_index", "frame_id"]
        if column_name in landmark_df.columns
    ]
    landmark_df = landmark_df.sort_values(sort_columns).reset_index(drop=True)
    audit_df = audit_df.sort_values(["video_id", "frame_id", "track_id", "face_index"]).reset_index(drop=True)
    return landmark_df, audit_df
