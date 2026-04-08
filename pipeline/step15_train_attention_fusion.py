from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from tqdm import tqdm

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


class AttentionFusionNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(6, 16),
            nn.ReLU(),
            nn.Linear(16, 3),
        )

    def forward(self, probs: torch.Tensor, confs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        gate_input = torch.cat([probs, confs], dim=1)
        weights = torch.softmax(self.gate(gate_input), dim=1)
        fused_prob = torch.sum(weights * probs, dim=1)
        return fused_prob, weights


def _feature_groups(window_df: pd.DataFrame) -> dict[str, list[str]]:
    usable = [column for column in window_df.columns if column not in NON_FEATURE_COLUMNS]
    expr_columns = sorted(column for column in usable if column.startswith("expr_"))
    pose_columns = sorted(column for column in usable if column.startswith("pose_"))
    eye_columns = sorted(column for column in usable if column.startswith("eye_"))
    if not expr_columns or not pose_columns or not eye_columns:
        raise ValueError("Missing modality features for attention fusion.")
    return {
        "expression": expr_columns,
        "head_pose": pose_columns,
        "eye_motion": eye_columns,
    }


def _split_windows(window_df: pd.DataFrame, split_payload: dict[str, object]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_df = window_df[window_df["video_id"].isin(split_payload["train_videos"])].copy()
    val_df = window_df[window_df["video_id"].isin(split_payload["val_videos"])].copy()
    test_df = window_df[window_df["video_id"].isin(split_payload["test_videos"])].copy()
    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError("One of the Phase 2 attention splits is empty.")
    return train_df, val_df, test_df


def _build_modal_model(seed: int) -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=seed,
                ),
            ),
        ]
    )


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


def _probability_stack(models: dict[str, Pipeline], frame_df: pd.DataFrame, feature_groups: dict[str, list[str]]) -> tuple[np.ndarray, dict[str, dict[str, float]]]:
    probs: list[np.ndarray] = []
    metrics: dict[str, dict[str, float]] = {}
    y_true = frame_df["label"].astype(int).tolist()
    for modality_name, feature_columns in feature_groups.items():
        modal_prob = models[modality_name].predict_proba(frame_df[feature_columns].to_numpy())[:, 1]
        modal_pred = (modal_prob >= 0.5).astype(int).tolist()
        metrics[modality_name] = binary_metrics(y_true, modal_pred)
        probs.append(modal_prob.reshape(-1, 1))
    return np.hstack(probs), metrics


def train_attention_fusion(
    config: dict,
    *,
    window_features_path: str | Path | None = None,
    split_json: str | Path | None = None,
    results_dir: str | Path | None = None,
    metrics_out: str | Path | None = None,
    bundle_out: str | Path | None = None,
) -> dict[str, object]:
    paths = resolved_paths(config)
    features_file = Path(window_features_path) if window_features_path else paths["multimodal_window_features_path"]
    split_file = Path(split_json) if split_json else paths["phase2_video_splits_json"]
    results_root = Path(results_dir) if results_dir else paths["phase2_attention_results_dir"]
    metrics_file = Path(metrics_out) if metrics_out else paths["phase2_attention_metrics_path"]
    bundle_file = Path(bundle_out) if bundle_out else paths["phase2_attention_bundle_path"]
    visualization_root = PROJECT_ROOT / "visualization" / results_root.name

    ensure_dir(results_root)
    ensure_dir(visualization_root)
    ensure_parent(metrics_file)
    ensure_parent(bundle_file)

    window_df = pd.read_parquet(features_file)
    split_payload = read_json(split_file)
    feature_groups = _feature_groups(window_df)
    train_df, val_df, test_df = _split_windows(window_df, split_payload)

    seed = int(config["splits"]["seed"])
    modal_models: dict[str, Pipeline] = {}
    for modality_name, feature_columns in feature_groups.items():
        model = _build_modal_model(seed)
        model.fit(train_df[feature_columns].to_numpy(), train_df["label"].astype(int).tolist())
        modal_models[modality_name] = model

    val_probs, val_modal_metrics = _probability_stack(modal_models, val_df, feature_groups)
    test_probs, test_modal_metrics = _probability_stack(modal_models, test_df, feature_groups)

    val_conf = np.abs(val_probs - 0.5) * 2.0
    test_conf = np.abs(test_probs - 0.5) * 2.0
    y_val = torch.tensor(val_df["label"].astype(int).to_numpy(), dtype=torch.float32)
    y_test = test_df["label"].astype(int).tolist()

    attention_model = AttentionFusionNet()
    optimizer = torch.optim.Adam(
        attention_model.parameters(),
        lr=float(config["phase2_models"]["attention_lr"]),
    )
    criterion = nn.BCELoss()

    val_prob_tensor = torch.tensor(val_probs, dtype=torch.float32)
    val_conf_tensor = torch.tensor(val_conf, dtype=torch.float32)
    for _ in tqdm(range(int(config["phase2_models"]["attention_epochs"])), desc="Attention fusion"):
        optimizer.zero_grad()
        fused_prob, _ = attention_model(val_prob_tensor, val_conf_tensor)
        loss = criterion(fused_prob, y_val)
        loss.backward()
        optimizer.step()

    attention_model.eval()
    with torch.no_grad():
        test_prob_tensor = torch.tensor(test_probs, dtype=torch.float32)
        test_conf_tensor = torch.tensor(test_conf, dtype=torch.float32)
        fused_prob, weights = attention_model(test_prob_tensor, test_conf_tensor)
        fused_prob_np = fused_prob.numpy()
        weights_np = weights.numpy()

    fused_pred = (fused_prob_np >= 0.5).astype(int).tolist()
    fused_metrics = binary_metrics(y_test, fused_pred)
    mean_weights = weights_np.mean(axis=0).tolist()

    confusion_path = visualization_root / "confusion_matrix.png"
    _save_confusion_matrix(y_test, fused_pred, confusion_path, "Phase 2 Attention Fusion")

    prediction_df = test_df[["sample_id", "video_id", "track_id", "start_sec", "end_sec", "label"]].copy()
    prediction_df["pred_label"] = fused_pred
    prediction_df["pred_focus_prob"] = fused_prob_np.tolist()
    prediction_df["weight_expression"] = weights_np[:, 0].tolist()
    prediction_df["weight_head_pose"] = weights_np[:, 1].tolist()
    prediction_df["weight_eye_motion"] = weights_np[:, 2].tolist()
    prediction_path = results_root / "attention_predictions.csv"
    prediction_df.to_csv(prediction_path, index=False, encoding="utf-8")

    joblib.dump(
        {
            "modal_models": modal_models,
            "feature_groups": feature_groups,
        },
        results_root / "modal_models.joblib",
    )
    torch.save(attention_model.state_dict(), bundle_file)

    metrics_payload = {
        "phase": "phase2",
        "fusion": "decision_attention",
        "window_count": int(len(window_df)),
        "split_summary": {
            "train_videos": split_payload["train_videos"],
            "val_videos": split_payload["val_videos"],
            "test_videos": split_payload["test_videos"],
            "train_windows": int(len(train_df)),
            "val_windows": int(len(val_df)),
            "test_windows": int(len(test_df)),
        },
        "modal_validation_metrics": val_modal_metrics,
        "modal_test_metrics": test_modal_metrics,
        "attention_test_metrics": fused_metrics,
        "mean_attention_weights": {
            "expression": float(mean_weights[0]),
            "head_pose": float(mean_weights[1]),
            "eye_motion": float(mean_weights[2]),
        },
        "artifacts": {
            "metrics_path": str(metrics_file),
            "bundle_path": str(bundle_file),
            "modal_models_path": str(results_root / "modal_models.joblib"),
            "prediction_path": str(prediction_path),
            "confusion_matrix_path": str(confusion_path),
        },
    }
    write_json(metrics_file, metrics_payload)
    return metrics_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Phase 2 decision-level attention fusion.")
    parser.add_argument("--config", default=None, help="Path to config JSON.")
    parser.add_argument("--window-features", default=None, help="Optional multimodal window parquet override.")
    parser.add_argument("--splits", default=None, help="Optional split JSON override.")
    parser.add_argument("--results-dir", default=None, help="Optional results directory override.")
    parser.add_argument("--metrics-out", default=None, help="Optional metrics JSON override.")
    parser.add_argument("--bundle-out", default=None, help="Optional attention bundle override.")
    args = parser.parse_args()

    config = load_config(args.config)
    metrics = train_attention_fusion(
        config,
        window_features_path=args.window_features,
        split_json=args.splits,
        results_dir=args.results_dir,
        metrics_out=args.metrics_out,
        bundle_out=args.bundle_out,
    )
    print(json.dumps(metrics["attention_test_metrics"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
