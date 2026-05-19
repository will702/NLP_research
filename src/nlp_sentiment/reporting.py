from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support

from .preprocessing import LABELS


def evaluate_predictions(
    model_name: str,
    y_true: list[str],
    y_pred: list[str],
    test_df: pd.DataFrame,
    artifact_dir: Path,
) -> dict[str, object]:
    model_dir = artifact_dir / model_name
    model_dir.mkdir(parents=True, exist_ok=True)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=list(LABELS), average="weighted", zero_division=0
    )
    metrics = {
        "model": model_name,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_weighted": precision,
        "recall_weighted": recall,
        "f1_weighted": f1,
    }
    report = classification_report(y_true, y_pred, labels=list(LABELS), zero_division=0)
    (model_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (model_dir / "classification_report.txt").write_text(report)

    cm = confusion_matrix(y_true, y_pred, labels=list(LABELS))
    pd.DataFrame(cm, index=LABELS, columns=LABELS).to_csv(model_dir / "confusion_matrix.csv")
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=LABELS, yticklabels=LABELS)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"Confusion Matrix - {model_name}")
    plt.tight_layout()
    plt.savefig(model_dir / "confusion_matrix.png", dpi=160)
    plt.close()

    predictions = test_df.copy()
    predictions["prediction"] = y_pred
    predictions.to_csv(model_dir / "predictions.csv", index=False)
    return metrics


def write_summary(metrics: list[dict[str, object]], test_df: pd.DataFrame, artifact_dir: Path) -> None:
    pd.DataFrame(metrics).sort_values("f1_weighted", ascending=False).to_csv(
        artifact_dir / "metrics_summary.csv", index=False
    )
    distribution = (
        test_df.groupby(["symbol", "label"]).size().rename("rows").reset_index()
        if "symbol" in test_df.columns
        else pd.DataFrame()
    )
    distribution.to_csv(artifact_dir / "sentiment_distribution_by_ticker.csv", index=False)
    (artifact_dir / "metrics_summary.json").write_text(json.dumps(metrics, indent=2))

