from __future__ import annotations

import json
import random

import numpy as np

from .config import load_config_from_args, parse_args
from .data import build_train_test
from .models import (
    run_qwen_benchmark,
    train_finbert_svm,
    train_roberta,
    train_tfidf_random_forest,
    train_tfidf_svm,
)
from .reporting import write_summary


def main() -> None:
    args = parse_args()
    config = load_config_from_args(args)
    random.seed(config.seed)
    np.random.seed(config.seed)
    config.artifact_dir.mkdir(parents=True, exist_ok=True)
    (config.artifact_dir / "resolved_config.json").write_text(
        json.dumps(_jsonable_config(config), indent=2)
    )

    train_df, test_df, data_summary = build_train_test(config)
    print(json.dumps(data_summary, indent=2))

    metrics = [
        train_tfidf_svm(train_df, test_df, config),
        train_tfidf_random_forest(train_df, test_df, config),
    ]
    if config.enable_finbert:
        metrics.append(train_finbert_svm(train_df, test_df, config))
    if config.enable_roberta:
        metrics.append(train_roberta(train_df, test_df, config))
    if config.enable_qwen:
        metrics.append(run_qwen_benchmark(test_df, config))
    write_summary(metrics, test_df, config.artifact_dir)
    print("Training complete. Artifacts:", config.artifact_dir)


def _jsonable_config(config):
    out = dict(config.__dict__)
    out["project_root"] = str(out["project_root"])
    out["artifact_dir"] = str(out["artifact_dir"])
    out["target_files"] = [str(p) for p in out["target_files"]]
    out["training_files"] = {k: str(v) for k, v in out["training_files"].items()}
    return out


if __name__ == "__main__":
    main()

