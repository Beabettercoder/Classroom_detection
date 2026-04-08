from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def get_project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    root = get_project_root()
    path = Path(config_path) if config_path else root / "configs" / "default.json"
    with path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    config["_project_root"] = str(root)
    config["_config_path"] = str(path.resolve())
    return config


def project_path(config: dict[str, Any], value: str | Path) -> Path:
    root = Path(config["_project_root"])
    path = Path(value)
    if path.is_absolute():
        return path
    return root / path


def resolved_paths(config: dict[str, Any]) -> dict[str, Path]:
    return {
        key: project_path(config, value)
        for key, value in config["paths"].items()
    }
