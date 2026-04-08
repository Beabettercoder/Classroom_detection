from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.config import load_config, resolved_paths
from utils.dlib_landmarks import build_landmark_dataframes
from utils.io import ensure_parent


def extract_dlib_landmarks(
    config: dict,
    *,
    detections_csv: str | Path | None = None,
    output_path: str | Path | None = None,
    audit_csv: str | Path | None = None,
) -> pd.DataFrame:
    root = Path(config["_project_root"])
    paths = resolved_paths(config)
    detections_file = Path(detections_csv) if detections_csv else paths["phase2_detections_csv"]
    output_file = Path(output_path) if output_path else paths["dlib_landmarks_path"]
    audit_file = Path(audit_csv) if audit_csv else paths["dlib_landmark_audit_csv"]

    ensure_parent(output_file)
    ensure_parent(audit_file)

    detections_df = pd.read_csv(detections_file)
    landmark_df, audit_df = build_landmark_dataframes(
        root=root,
        detections_df=detections_df,
        predictor_path=paths["dlib_predictor_path"],
    )
    landmark_df.to_parquet(output_file, index=False)
    audit_df.to_csv(audit_file, index=False, encoding="utf-8")
    return landmark_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract Dlib 68-point landmarks for accepted face tracks.")
    parser.add_argument("--config", default=None, help="Path to config JSON.")
    parser.add_argument("--detections-csv", default=None, help="Optional detections CSV override.")
    parser.add_argument("--output", default=None, help="Optional landmark parquet output override.")
    parser.add_argument("--audit-csv", default=None, help="Optional audit CSV output override.")
    args = parser.parse_args()

    config = load_config(args.config)
    extract_dlib_landmarks(
        config,
        detections_csv=args.detections_csv,
        output_path=args.output,
        audit_csv=args.audit_csv,
    )


if __name__ == "__main__":
    main()
