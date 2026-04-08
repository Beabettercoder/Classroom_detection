from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.config import load_config, resolved_paths
from utils.io import ensure_dir, ensure_parent, read_json, write_json
from utils.metrics import binary_metrics, confusion_counts


NON_FEATURE_COLUMNS = {"sample_id", "video_id", "track_id", "start_sec", "end_sec", "label", "frame_count"}


def _feature_columns(window_df: pd.DataFrame) -> list[str]:
    feature_columns = [column for column in window_df.columns if column not in NON_FEATURE_COLUMNS]
    if not feature_columns:
        raise ValueError("No feature columns found in window feature parquet.")
    return sorted(feature_columns)


def _build_pipeline(config: dict, c_value: float) -> Pipeline:
    svm_cfg = config["svm"]
    split_cfg = config["splits"]
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "svm",
                SVC(
                    C=float(c_value),
                    kernel=str(svm_cfg["kernel"]),
                    probability=bool(svm_cfg["probability"]),
                    class_weight=svm_cfg["class_weight"],
                    random_state=int(split_cfg["seed"]),
                ),
            ),
        ]
    )


def _split_windows(window_df: pd.DataFrame, split_payload: dict[str, object]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_df = window_df[window_df["video_id"].isin(split_payload["train_videos"])].copy()
    val_df = window_df[window_df["video_id"].isin(split_payload["val_videos"])].copy()
    test_df = window_df[window_df["video_id"].isin(split_payload["test_videos"])].copy()

    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError("One of the splits is empty. Check video_splits.json or labelled windows.")
    return train_df, val_df, test_df


def _save_confusion_matrix(y_true: list[int], y_pred: list[int], output_path: Path) -> None:
    counts = confusion_counts(y_true, y_pred)
    matrix = [
        [counts["tn"], counts["fp"]],
        [counts["fn"], counts["tp"]],
    ]

    ensure_parent(output_path)
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(matrix, cmap="Blues")
    ax.set_xticks([0, 1], labels=["Pred 0", "Pred 1"])
    ax.set_yticks([0, 1], labels=["True 0", "True 1"])
    ax.set_title("Phase 1 Confusion Matrix")
    for row_index, row in enumerate(matrix):
        for column_index, value in enumerate(row):
            ax.text(column_index, row_index, str(value), ha="center", va="center", color="black")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def train_phase1_svm(
    config: dict,
    *,
    window_features_path: str | Path | None = None,
    split_json: str | Path | None = None,
    model_out: str | Path | None = None,
    metrics_out: str | Path | None = None,
    results_dir: str | Path | None = None,
) -> dict[str, object]:
    paths = resolved_paths(config)
    features_file = Path(window_features_path) if window_features_path else paths["expression_window_features"]
    split_file = Path(split_json) if split_json else paths["video_splits_json"]
    model_file = Path(model_out) if model_out else paths["phase1_model_path"]
    metrics_file = Path(metrics_out) if metrics_out else paths["phase1_metrics_path"]
    results_root = Path(results_dir) if results_dir else paths["phase1_results_dir"]
    visualization_root = PROJECT_ROOT / "visualization" / results_root.name

    ensure_dir(results_root)
    ensure_dir(visualization_root)
    ensure_parent(model_file)
    ensure_parent(metrics_file)

    window_df = pd.read_parquet(features_file)
    split_payload = read_json(split_file)
    feature_columns = _feature_columns(window_df)

    if window_df[feature_columns].isnull().any().any():
        raise ValueError("Window feature parquet contains NaN values.")

    train_df, val_df, test_df = _split_windows(window_df, split_payload)
    if train_df["label"].nunique() < 2:
        raise ValueError("Training split must contain both classes for SVM.")

    x_train = train_df[feature_columns].to_numpy()
    y_train = train_df["label"].astype(int).tolist()
    x_val = val_df[feature_columns].to_numpy()
    y_val = val_df["label"].astype(int).tolist()
    x_test = test_df[feature_columns].to_numpy()
    y_test = test_df["label"].astype(int).tolist()

    search_results: list[dict[str, object]] = []
    best_c: float | None = None
    best_val_f1 = -1.0
    best_val_accuracy = -1.0

    for c_value in config["svm"]["c_values"]:
        pipeline = _build_pipeline(config, float(c_value))
        pipeline.fit(x_train, y_train)
        val_pred = pipeline.predict(x_val).tolist()
        val_metrics = binary_metrics(y_val, val_pred)
        val_metrics["c_value"] = float(c_value)
        search_results.append(val_metrics)

        score_key = (val_metrics["f1"], val_metrics["accuracy"])
        if score_key > (best_val_f1, best_val_accuracy):
            best_c = float(c_value)
            best_val_f1 = float(val_metrics["f1"])
            best_val_accuracy = float(val_metrics["accuracy"])

    if best_c is None:
        raise RuntimeError("Failed to select a best C value for SVM.")

    train_val_df = pd.concat([train_df, val_df], ignore_index=True)
    x_train_val = train_val_df[feature_columns].to_numpy()
    y_train_val = train_val_df["label"].astype(int).tolist()

    final_pipeline = _build_pipeline(config, best_c)
    final_pipeline.fit(x_train_val, y_train_val)
    test_pred = final_pipeline.predict(x_test).tolist()
    test_prob = final_pipeline.predict_proba(x_test)[:, 1].tolist()
    test_metrics = binary_metrics(y_test, test_pred)

    confusion_path = visualization_root / "confusion_matrix.png"
    _save_confusion_matrix(y_test, test_pred, confusion_path)

    misclassified_df = test_df.copy()
    misclassified_df["pred_label"] = test_pred
    misclassified_df["pred_focus_prob"] = test_prob
    misclassified_df = misclassified_df[misclassified_df["label"] != misclassified_df["pred_label"]]
    misclassified_path = results_root / "misclassified_windows.csv"
    misclassified_df.to_csv(misclassified_path, index=False, encoding="utf-8")

    model_bundle = {
        "pipeline": final_pipeline,
        "feature_columns": feature_columns,
        "best_c": best_c,
        "window_seconds": float(config["windowing"]["window_seconds"]),
        "stride_seconds": float(config["windowing"]["stride_seconds"]),
        "label_mapping": {"not_focused": 0, "focused": 1},
    }
    joblib.dump(model_bundle, model_file)

    metrics_payload = {
        "phase": "phase1",
        "model": "svm_linear_expression_only",
        "best_c": best_c,
        "feature_count": len(feature_columns),
        "window_count": int(len(window_df)),
        "split_summary": {
            "train_videos": split_payload["train_videos"],
            "val_videos": split_payload["val_videos"],
            "test_videos": split_payload["test_videos"],
            "train_windows": int(len(train_df)),
            "val_windows": int(len(val_df)),
            "test_windows": int(len(test_df)),
        },
        "validation_search": search_results,
        "test_metrics": test_metrics,
        "artifacts": {
            "model_path": str(model_file),
            "metrics_path": str(metrics_file),
            "confusion_matrix_path": str(confusion_path),
            "misclassified_windows_path": str(misclassified_path),
        },
    }
    write_json(metrics_file, metrics_payload)
    return metrics_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Phase 1 linear SVM on expression windows.")
    parser.add_argument("--config", default=None, help="Path to config JSON.")
    parser.add_argument("--window-features", default=None, help="Optional window feature parquet override.")
    parser.add_argument("--splits", default=None, help="Optional split JSON override.")
    parser.add_argument("--model-out", default=None, help="Optional joblib model output override.")
    parser.add_argument("--metrics-out", default=None, help="Optional metrics JSON override.")
    parser.add_argument("--results-dir", default=None, help="Optional results directory override.")
    parser.add_argument("--output-dir", default=None, help="Optional output directory override.")
    args = parser.parse_args()

    config = load_config(args.config)
    train_phase1_svm(
        config,
        window_features_path=args.window_features,
        split_json=args.splits,
        model_out=args.model_out,
        metrics_out=args.metrics_out,
        results_dir=args.output_dir or args.results_dir,
    )


if __name__ == "__main__":
    main()
