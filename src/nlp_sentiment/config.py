from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class PipelineConfig:
    project_root: Path
    artifact_dir: Path
    seed: int = 42
    test_size: float = 0.2
    smoke_test: bool = False
    smoke_rows: int = 180
    labels: tuple[str, str, str] = ("Positif", "Negatif", "Netral")
    target_files: list[Path] = field(default_factory=list)
    training_files: dict[str, Path] = field(default_factory=dict)
    huggingface_datasets: list[dict[str, Any]] = field(default_factory=list)
    tfidf_max_features: int = 50_000
    random_forest_estimators: int = 300
    finbert_model_name: str = "michaelmanurung/finbert-indonesia"
    roberta_model_name: str = "will702/indo-roBERTa-financial-sentiment-v2"
    qwen_model_name: str = "Qwen/Qwen2.5-7B-Instruct"
    enable_finbert: bool = True
    enable_roberta: bool = True
    enable_qwen: bool = True
    roberta_epochs: float = 3.0
    roberta_batch_size: int = 16
    roberta_max_length: int = 192
    roberta_learning_rate: float = 2e-5
    qwen_max_new_tokens: int = 4
    qwen_max_input_chars: int = 700

    @classmethod
    def from_json(cls, path: Path, overrides: dict[str, Any] | None = None) -> "PipelineConfig":
        data = json.loads(path.read_text())
        overrides = overrides or {}
        data.update({k: v for k, v in overrides.items() if v is not None})

        project_root = Path(data.get("project_root", ".")).expanduser().resolve()
        artifact_dir = Path(data.get("artifact_dir", "outputs")).expanduser()
        if not artifact_dir.is_absolute():
            artifact_dir = project_root / artifact_dir

        target_files = [resolve_path(project_root, p) for p in data.get("target_files", [])]
        training_files = {
            name: resolve_path(project_root, p)
            for name, p in data.get("training_files", {}).items()
        }

        data["project_root"] = project_root
        data["artifact_dir"] = artifact_dir
        data["target_files"] = target_files
        data["training_files"] = training_files
        return cls(**data)


def resolve_path(project_root: Path, value: str | Path) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    return (project_root / path).resolve()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Indonesian financial sentiment models.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.json"))
    parser.add_argument("--artifact-dir", type=Path)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--disable-finbert", action="store_true")
    parser.add_argument("--disable-roberta", action="store_true")
    parser.add_argument("--disable-qwen", action="store_true")
    return parser.parse_args()


def load_config_from_args(args: argparse.Namespace) -> PipelineConfig:
    overrides: dict[str, Any] = {
        "artifact_dir": str(args.artifact_dir) if args.artifact_dir else None,
        "smoke_test": True if args.smoke_test else None,
        "enable_finbert": False if args.disable_finbert else None,
        "enable_roberta": False if args.disable_roberta else None,
        "enable_qwen": False if args.disable_qwen else None,
    }
    return PipelineConfig.from_json(args.config, overrides=overrides)
