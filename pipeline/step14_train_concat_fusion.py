from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.config import load_config, resolved_paths
from utils.io import ensure_dir, ensure_parent, read_json, write_json
from utils.metrics import binary_metrics, confusion_counts


NON_FEATURE_COLUMNS = {
    "sample_id",
    "video_id",
    "track_id",
    "start_sec",
    "end_sec",
    "label",
    "expr_frame_count",
    "pose_frame_count",
    "eye_frame_count",
}


def _feature_groups(window_df: pd.DataFrame) -> dict[str, list[str]]:
    usable = [column for column in window_df.columns if column not in NON_FEATURE_COLUMNS]
    expr_columns = sorted(column for column in usable if column.startswith("expr_"))
    pose_columns = sorted(column for column in usable if column.startswith("pose_"))
    eye_columns = sorted(column for column in usable if column.startswith("eye_"))
    concat_columns = sorted(expr_columns + pose_columns + eye_columns)
    if not expr_columns or not pose_columns or not eye_columns:
        raise ValueError("Missing one or more modality feature groups in multimodal window parquet.")
    return {
        "expression": expr_columns,
        "head_pose": pose_columns,
        "eye_motion": eye_columns,
        "concat": concat_columns,
    }


def _split_windows(window_df: pd.DataFrame, split_payload: dict[str, object]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_df = window_df[window_df["video_id"].isin(split_payload["train_videos"])].copy()
    val_df = window_df[window_df["video_id"].isin(split_payload["val_videos"])].copy()
    test_df = window_df[window_df["video_id"].isin(split_payload["test_videos"])].copy()
    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError("One of the Phase 2 splits is empty.")
    return train_df, val_df, test_df


def _build_estimator(config: dict, model_name: str, *, c_value: float | None = None):
    phase2_cfg = config["phase2_models"]
    seed = int(config["splits"]["seed"])
    if model_name == "svm":
        if c_value is None:
            raise ValueError("SVM requires c_value.")
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "svm",
                    SVC(
                        C=float(c_value),
                        kernel="linear",
                        probability=True,
                        class_weight="balanced",
                        random_state=seed,
                    ),
                ),
            ]
        )
    if model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=int(phase2_cfg["rf_n_estimators"]),
            max_depth=phase2_cfg["rf_max_depth"],
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        )
    if model_name == "mlp":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "mlp",
                    MLPClassifier(
                        hidden_layer_sizes=tuple(int(value) for value in phase2_cfg["mlp_hidden_sizes"]),
                        max_iter=int(phase2_cfg["mlp_max_iter"]),
                        early_stopping=True,
                        random_state=seed,
                    ),
                ),
            ]
        )
    raise ValueError(f"Unsupported model: {model_name}")


def _save_confusion_matrix(y_true: list[int], y_pred: list[int], output_path: Path, title: str) -> None:
    counts = confusion_counts(y_true, y_pred)
    matrix = [[counts["tn"], counts["fp"]], [counts["fn"], counts["tp"]]]
    ensure_parent(output_path)
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(matrix, cmap="Blues")
    ax.set_xticks([0, 1], labels=["Pred 0", "Pred 1"])
    ax.set_yticks([0, 1], labels=["True 0", "True 1"])
    ax.set_title(title)
    for row_index, row in enumerate(matrix):
        for column_index, value in enumerate(row):
            ax.text(column_index, row_index, str(value), ha="center", va="center", color="black")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def train_concat_fusion_models(
    config: dict,
    *,
    window_features_path: str | Path | None = None,
    split_json: str | Path | None = None,
    results_dir: str | Path | None = None,
    model_out: str | Path | None = None,
    metrics_out: str | Path | None = None,
) -> dict[str, object]:
    paths = resolved_paths(config)
    features_file = Path(window_features_path) if window_features_path else paths["multimodal_window_features_path"]
    split_file = Path(split_json) if split_json else paths["phase2_video_splits_json"]
    results_root = Path(results_dir) if results_dir else paths["phase2_concat_results_dir"]
    model_file = Path(model_out) if model_out else paths["phase2_concat_model_path"]
    metrics_file = Path(metrics_out) if metrics_out else paths["phase2_concat_metrics_path"]
    visualization_root = PROJECT_ROOT / "visualization" / results_root.name

    ensure_dir(results_root)
    ensure_dir(visualization_root)
    ensure_parent(model_file)
    ensure_parent(metrics_file)

    window_df = pd.read_parquet(features_file)
    split_payload = read_json(split_file)
    feature_groups = _feature_groups(window_df)
    train_df, val_df, test_df = _split_windows(window_df, split_payload)

    results: list[dict[str, object]] = []
    best_concat_key = (-1.0, -1.0)
    best_concat_bundle: dict[str, object] | None = None
    best_concat_result: dict[str, object] | None = None

    for modality_name, feature_columns in feature_groups.items():
        x_train = train_df[feature_columns].to_numpy()
        y_train = train_df["label"].astype(int).tolist()
        x_val = val_df[feature_columns].to_numpy()
        y_val = val_df["label"].astype(int).tolist()
        x_test = test_df[feature_columns].to_numpy()
        y_test = test_df["label"].astype(int).tolist()

        if train_df["label"].nunique() < 2:
            raise ValueError("Training split must contain both classes.")

        for model_name in ["svm", "random_forest", "mlp"]:
            best_local_val = (-1.0, -1.0)
            best_local_c = None
            if model_name == "svm":
                candidates = [float(value) for value in config["svm"]["c_values"]]
            else:
                candidates = [None]

            for c_value in candidates:
                estimator = _build_estimator(config, model_name, c_value=c_value)
                estimator.fit(x_train, y_train)
                val_pred = estimator.predict(x_val).tolist()
                val_metrics = binary_metrics(y_val, val_pred)
                if (val_metrics["f1"], val_metrics["accuracy"]) > best_local_val:
                    best_local_val = (val_metrics["f1"], val_metrics["accuracy"])
                    best_local_c = c_value

            final_estimator = _build_estimator(config, model_name, c_value=best_local_c)
            train_val_df = pd.concat([train_df, val_df], ignore_index=True)
            x_train_val = train_val_df[feature_columns].to_numpy()
            y_train_val = train_val_df["label"].astype(int).tolist()
            final_estimator.fit(x_train_val, y_train_val)
            test_pred = final_estimator.predict(x_test).tolist()
            test_prob = final_estimator.predict_proba(x_test)[:, 1].tolist()
            result = {
                "modality": modality_name,
                "model": model_name,
                "feature_count": len(feature_columns),
                "best_c": None if best_local_c is None else float(best_local_c),
                "validation_metrics": {
                    "f1": float(best_local_val[0]),
                    "accuracy": float(best_local_val[1]),
                },
                "test_metrics": binary_metrics(y_test, test_pred),
            }
            results.append(result)

            if modality_name == "concat" and (best_local_val[0], best_local_val[1]) > best_concat_key:
                best_concat_key = (best_local_val[0], best_local_val[1])
                best_concat_bundle = {
                    "model": final_estimator,
                    "feature_columns": feature_columns,
                    "modality": modality_name,
                    "model_name": model_name,
                }
                best_concat_result = {
                    **result,
                    "test_predictions": test_pred,
                    "test_probabilities": test_prob,
                }

    if best_concat_bundle is None or best_concat_result is None:
        raise RuntimeError("Failed to train any concat fusion model.")

    joblib.dump(best_concat_bundle, model_file)
    confusion_path = visualization_root / "confusion_matrix.png"
    _save_confusion_matrix(
        test_df["label"].astype(int).tolist(),
        list(best_concat_result["test_predictions"]),
        confusion_path,
        "Phase 2 Concat Fusion",
    )

    result_df = pd.DataFrame(
        [
            {
                "modality": item["modality"],
                "model": item["model"],
                "feature_count": item["feature_count"],
                "val_f1": item["validation_metrics"]["f1"],
                "val_accuracy": item["validation_metrics"]["accuracy"],
                "test_accuracy": item["test_metrics"]["accuracy"],
                "test_precision": item["test_metrics"]["precision"],
                "test_recall": item["test_metrics"]["recall"],
                "test_f1": item["test_metrics"]["f1"],
            }
            for item in results
        ]
    )
    result_table_path = results_root / "comparison_table.csv"
    result_df.to_csv(result_table_path, index=False, encoding="utf-8")

    metrics_payload = {
        "phase": "phase2",
        "fusion": "feature_concat",
        "window_count": int(len(window_df)),
        "split_summary": {
            "train_videos": split_payload["train_videos"],
            "val_videos": split_payload["val_videos"],
            "test_videos": split_payload["test_videos"],
            "train_windows": int(len(train_df)),
            "val_windows": int(len(val_df)),
            "test_windows": int(len(test_df)),
        },
        "results": results,
        "best_concat_model": {
            "modality": best_concat_result["modality"],
            "model": best_concat_result["model"],
            "feature_count": best_concat_result["feature_count"],
            "validation_metrics": best_concat_result["validation_metrics"],
            "test_metrics": best_concat_result["test_metrics"],
        },
        "artifacts": {
            "model_path": str(model_file),
            "metrics_path": str(metrics_file),
            "comparison_table_path": str(result_table_path),
            "confusion_matrix_path": str(confusion_path),
        },
    }
    write_json(metrics_file, metrics_payload)
    return metrics_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Phase 2 single-modal and concat fusion models.")
    parser.add_argument("--config", default=None, help="Path to config JSON.")
    parser.add_argument("--window-features", default=None, help="Optional multimodal window parquet override.")
    parser.add_argument("--splits", default=None, help="Optional split JSON override.")
    parser.add_argument("--results-dir", default=None, help="Optional results directory override.")
    parser.add_argument("--model-out", default=None, help="Optional best model output override.")
    parser.add_argument("--metrics-out", default=None, help="Optional metrics JSON override.")
    args = parser.parse_args()

    config = load_config(args.config)
    metrics = train_concat_fusion_models(
        config,
        window_features_path=args.window_features,
        split_json=args.splits,
        results_dir=args.results_dir,
        model_out=args.model_out,
        metrics_out=args.metrics_out,
    )
    print(json.dumps(metrics["best_concat_model"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
