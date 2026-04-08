from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.config import load_config, resolved_paths
from utils.io import ensure_parent, write_json
from utils.dlib_landmarks import load_dlib_predictor


def check_dlib_environment(
    config: dict,
    *,
    output_path: str | Path | None = None,
) -> dict[str, object]:
    paths = resolved_paths(config)
    report_file = Path(output_path) if output_path else paths["phase2_dlib_report_path"]
    ensure_parent(report_file)

    predictor_path = paths["dlib_predictor_path"]
    report: dict[str, object] = {
        "phase": "phase2",
        "gate": "dlib_env",
        "dlib_import_ok": False,
        "predictor_exists": predictor_path.exists(),
        "predictor_path": str(predictor_path),
        "ready": False,
        "error": "",
    }
    try:
        dlib, _ = load_dlib_predictor(predictor_path)
        report["dlib_import_ok"] = True
        report["dlib_version"] = getattr(dlib, "__version__", "unknown")
        report["ready"] = True
    except Exception as exc:
        report["error"] = str(exc)

    write_json(report_file, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Check whether Phase 2 Dlib dependencies are ready.")
    parser.add_argument("--config", default=None, help="Path to config JSON.")
    parser.add_argument("--output", default=None, help="Optional JSON report output override.")
    args = parser.parse_args()

    config = load_config(args.config)
    report = check_dlib_environment(config, output_path=args.output)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
