from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.config import load_config, resolved_paths
from utils.io import ensure_parent


class FaceDataset(Dataset):
    def __init__(self, root: Path, frame_rows: list[dict[str, object]], transform: transforms.Compose):
        self.root = root
        self.frame_rows = frame_rows
        self.transform = transform

    def __len__(self) -> int:
        return len(self.frame_rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        row = self.frame_rows[index]
        image_path = self.root / str(row["face_path"])
        image = Image.open(image_path).convert("RGB")
        return self.transform(image), index


def _build_backbone(expression_cfg: dict) -> tuple[nn.Module, transforms.Compose]:
    backbone_name = str(expression_cfg["backbone"]).lower()
    if backbone_name != "resnet18":
        raise ValueError("Phase 1 only supports ResNet18 for expression features.")

    weight_mode = str(expression_cfg.get("weights", "imagenet")).lower()
    if weight_mode == "imagenet":
        if hasattr(models, "ResNet18_Weights"):
            weights = models.ResNet18_Weights.DEFAULT
            transform = weights.transforms()
            model = models.resnet18(weights=weights)
        else:
            # Fallback for older torchvision builds such as 0.12 in legacy CUDA envs.
            transform = transforms.Compose(
                [
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                    transforms.Normalize(
                        mean=(0.485, 0.456, 0.406),
                        std=(0.229, 0.224, 0.225),
                    ),
                ]
            )
            model = models.resnet18(pretrained=True)
    elif weight_mode == "none":
        transform = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225),
                ),
            ]
        )
        model = models.resnet18(weights=None)
    else:
        raise ValueError(f"Unsupported expression weight mode: {weight_mode}")

    feature_extractor = nn.Sequential(*list(model.children())[:-1])
    feature_extractor.eval()
    return feature_extractor, transform


def extract_expression_features(
    config: dict,
    *,
    detections_csv: str | Path | None = None,
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    root = Path(config["_project_root"])
    paths = resolved_paths(config)
    expression_cfg = config["expression"]

    detections_path = Path(detections_csv) if detections_csv else paths["detections_csv"]
    output_file = Path(output_path) if output_path else paths["expression_frame_features"]
    ensure_parent(output_file)

    detections_df = pd.read_csv(detections_path)
    accepted_df = detections_df[detections_df["accepted"] == 1].copy()
    if accepted_df.empty:
        raise ValueError("No accepted aligned faces found in detections CSV.")

    frame_rows = accepted_df.to_dict("records")
    model, transform = _build_backbone(expression_cfg)
    device = torch.device(str(expression_cfg.get("device", "cpu")))
    model = model.to(device)

    dataset = FaceDataset(root, frame_rows, transform)
    dataloader = DataLoader(
        dataset,
        batch_size=int(expression_cfg["batch_size"]),
        shuffle=False,
        num_workers=int(expression_cfg["num_workers"]),
    )

    results: list[dict[str, object]] = []
    passthrough_fields = [
        "selection_mode",
        "detected_face_count",
        "valid_face_count",
        "face_index",
        "face_tag",
        "track_id",
        "track_status",
        "track_match_distance",
        "track_gap_frames",
        "bbox_center_x",
        "bbox_center_y",
        "bbox_area",
    ]
    with torch.no_grad():
        for images, batch_indices in tqdm(dataloader, desc="Expression features"):
            images = images.to(device)
            batch_features = model(images).flatten(1).cpu().numpy()
            for feature_vector, row_index in zip(batch_features, batch_indices.tolist()):
                row = frame_rows[row_index]
                record = {
                    "video_id": row["video_id"],
                    "frame_id": row["frame_id"],
                    "frame_path": row["frame_path"],
                    "face_path": row["face_path"],
                    "timestamp_sec": float(row["timestamp_sec"]),
                    "source_frame_index": int(row["source_frame_index"]),
                    "face_score": float(row["face_score"]),
                }
                for field_name in passthrough_fields:
                    if field_name in row and not pd.isna(row[field_name]):
                        record[field_name] = row[field_name]
                for feature_index, value in enumerate(feature_vector.tolist()):
                    record[f"expr_{feature_index:03d}"] = float(value)
                results.append(record)

    feature_df = pd.DataFrame(results)
    sort_columns = [
        column_name
        for column_name in ["video_id", "timestamp_sec", "track_id", "face_index", "frame_id"]
        if column_name in feature_df.columns
    ]
    feature_df = feature_df.sort_values(sort_columns).reset_index(drop=True)
    feature_df.to_parquet(output_file, index=False)
    return feature_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract ResNet18 expression features from aligned faces.")
    parser.add_argument("--config", default=None, help="Path to config JSON.")
    parser.add_argument("--detections-csv", default=None, help="Optional detections CSV override.")
    parser.add_argument("--output", default=None, help="Optional parquet output override.")
    args = parser.parse_args()

    config = load_config(args.config)
    extract_expression_features(
        config,
        detections_csv=args.detections_csv,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
