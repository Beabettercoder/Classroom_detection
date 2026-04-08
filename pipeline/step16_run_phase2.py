from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from step10_dlib_landmarks import extract_dlib_landmarks
from step11_head_pose import extract_head_pose_features
from step12_eye_motion import extract_eye_motion_features
from step13_build_multimodal_windows import build_multimodal_window_features
from step14_train_concat_fusion import train_concat_fusion_models
from step15_train_attention_fusion import train_attention_fusion
from step9_check_dlib_env import check_dlib_environment
from utils.config import load_config


def run_phase2_pipeline(config: dict) -> dict[str, object]:
    dlib_report = check_dlib_environment(config)
    if not bool(dlib_report["ready"]):
        raise RuntimeError(
            f"Phase 2 cannot start until Dlib is ready. Details: {dlib_report['error']}"
        )

    extract_dlib_landmarks(config)
    extract_head_pose_features(config)
    extract_eye_motion_features(config)
    build_multimodal_window_features(config)
    concat_metrics = train_concat_fusion_models(config)
    attention_metrics = train_attention_fusion(config)
    return {
        "dlib_gate": dlib_report,
        "concat": concat_metrics["best_concat_model"],
        "attention": attention_metrics["attention_test_metrics"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the full Phase 2 multimodal pipeline.")
    parser.add_argument("--config", default=None, help="Path to config JSON.")
    args = parser.parse_args()

    config = load_config(args.config)
    report = run_phase2_pipeline(config)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
