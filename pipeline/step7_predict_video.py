from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from step1_extract_frames import extract_frames
from step2_mtcnn_faces import run_mtcnn_alignment
from step3_resnet_features import extract_expression_features
from step4_build_windows import build_sliding_windows_for_video
from utils.config import load_config, resolved_paths
from utils.io import ensure_dir


def run_offline_window_inference(
    config: dict,
    *,
    video_path: str | Path,
    model_path: str | Path | None = None,
    output_csv: str | Path | None = None,
) -> pd.DataFrame:
    paths = resolved_paths(config)
    window_cfg = config["windowing"]
    video_file = Path(video_path)
    model_file = Path(model_path) if model_path else paths["phase1_model_path"]

    if not video_file.exists():
        raise FileNotFoundError(f"Video not found: {video_file}")

    inference_root = ensure_dir(paths["phase1_results_dir"] / "inference" / video_file.stem)
    frame_manifest = inference_root / "frame_index.csv"
    detection_csv = inference_root / "mtcnn_detections.csv"
    feature_parquet = inference_root / "expression_frame_features.parquet"
    output_file = Path(output_csv) if output_csv else inference_root / f"{video_file.stem}_window_predictions.csv"

    extract_frames(
        config,
        video_path=video_file,
        output_root=inference_root / "frames",
        manifest_path=frame_manifest,
    )
    run_mtcnn_alignment(
        config,
        frame_manifest_path=frame_manifest,
        output_faces_dir=inference_root / "faces",
        detections_csv=detection_csv,
    )
    frame_df = extract_expression_features(
        config,
        detections_csv=detection_csv,
        output_path=feature_parquet,
    )
    video_frame_df = frame_df[frame_df["video_id"] == video_file.stem].copy()
    if video_frame_df.empty:
        raise ValueError("No expression features were extracted for the requested video.")

    window_df = build_sliding_windows_for_video(
        video_frame_df,
        window_seconds=float(window_cfg["window_seconds"]),
        stride_seconds=float(window_cfg["stride_seconds"]),
        min_frames_per_window=int(window_cfg["min_frames_per_window"]),
    )

    model_bundle = joblib.load(model_file)
    feature_columns = model_bundle["feature_columns"]
    missing_columns = [column for column in feature_columns if column not in window_df.columns]
    if missing_columns:
        raise ValueError(f"Missing expected window features for inference: {missing_columns[:5]}")

    pipeline = model_bundle["pipeline"]
    x_window = window_df[feature_columns].to_numpy()
    pred_label = pipeline.predict(x_window).tolist()
    pred_focus_prob = pipeline.predict_proba(x_window)[:, 1].tolist()

    output_df = window_df[["video_id", "start_sec", "end_sec", "frame_count"]].copy()
    output_df["pred_label"] = pred_label
    output_df["pred_focus_prob"] = pred_focus_prob
    output_df["pred_not_focus_prob"] = [1.0 - value for value in pred_focus_prob]
    output_df.to_csv(output_file, index=False, encoding="utf-8")
    return output_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 1 offline window inference on one video.")
    parser.add_argument("--config", default=None, help="Path to config JSON.")
    parser.add_argument("--video", required=True, help="Input video path.")
    parser.add_argument("--model", default=None, help="Optional trained model path override.")
    parser.add_argument("--output-csv", default=None, help="Optional prediction CSV override.")
    args = parser.parse_args()

    config = load_config(args.config)
    run_offline_window_inference(
        config,
        video_path=args.video,
        model_path=args.model,
        output_csv=args.output_csv,
    )


if __name__ == "__main__":
    main()
