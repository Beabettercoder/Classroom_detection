from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from step1_extract_frames import extract_frames
from step2_mtcnn_faces import run_mtcnn_alignment
from step3_resnet_features import extract_expression_features
from step4_build_windows import build_labelled_window_features
from step5_split_videos import make_video_splits
from step6_train_svm import train_phase1_svm
from utils.config import load_config


def run_phase1_pipeline(config: dict) -> dict[str, object]:
    # Phase 1 is intentionally linear: preprocess first, then build windows, split, and train.
    extract_frames(config)
    run_mtcnn_alignment(config)
    extract_expression_features(config)
    build_labelled_window_features(config)
    make_video_splits(config)
    return train_phase1_svm(config)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the full Phase 1 expression-only pipeline.")
    parser.add_argument("--config", default=None, help="Path to config JSON.")
    args = parser.parse_args()

    config = load_config(args.config)
    metrics = run_phase1_pipeline(config)
    print(json.dumps(metrics["test_metrics"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
