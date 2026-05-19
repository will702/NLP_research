from __future__ import annotations

import modal


APP_NAME = "indonesian-financial-sentiment"
VOLUME_NAME = "indonesian-financial-sentiment-artifacts"

app = modal.App(APP_NAME)
artifact_volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .uv_pip_install(
        "pandas",
        "numpy",
        "scikit-learn",
        "matplotlib",
        "seaborn",
        "joblib",
        "tqdm",
        "Sastrawi",
        "datasets",
        "transformers",
        "accelerate",
        "torch",
        "bitsandbytes",
    )
    .add_local_dir("src", remote_path="/root/src", copy=True)
    .add_local_dir("configs", remote_path="/root/configs", copy=True)
    .add_local_dir("NLP_qwen", remote_path="/root/NLP_qwen", copy=True)
    .add_local_file("../df_train_master_cleaned.csv", remote_path="/root/df_train_master_cleaned.csv", copy=True)
    .add_local_file("../cnbc_sentiment.csv", remote_path="/root/cnbc_sentiment.csv", copy=True)
    .add_local_file("../IDSMSA.csv", remote_path="/root/IDSMSA.csv", copy=True)
)


@app.function(
    image=image,
    gpu=["L40S", "A100-40GB", "A10G"],
    timeout=60 * 60 * 10,
    volumes={"/artifacts": artifact_volume},
)
def run_full_comparison(
    smoke_test: bool = False,
    enable_finbert: bool = True,
    enable_roberta: bool = True,
    enable_qwen: bool = True,
) -> str:
    import json
    import sys
    from pathlib import Path

    sys.path.insert(0, "/root/src")
    from nlp_sentiment.config import PipelineConfig
    from nlp_sentiment.data import build_train_test
    from nlp_sentiment.models import (
        run_qwen_benchmark,
        train_finbert_svm,
        train_roberta,
        train_tfidf_random_forest,
        train_tfidf_svm,
    )
    from nlp_sentiment.reporting import write_summary

    config = PipelineConfig.from_json(
        Path("/root/configs/default.json"),
        overrides={
            "project_root": "/root",
            "artifact_dir": "/artifacts/full_comparison_smoke" if smoke_test else "/artifacts/full_comparison",
            "training_files": {
                "master": "/root/df_train_master_cleaned.csv",
                "cnbc": "/root/cnbc_sentiment.csv",
                "idsmsa": "/root/IDSMSA.csv",
            },
            "smoke_test": smoke_test,
            "enable_finbert": enable_finbert,
            "enable_roberta": enable_roberta,
            "enable_qwen": enable_qwen,
        },
    )
    config.artifact_dir.mkdir(parents=True, exist_ok=True)
    train_df, test_df, summary = build_train_test(config)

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
    artifact_volume.commit()
    return json.dumps({"artifact_dir": str(config.artifact_dir), "data_summary": summary, "metrics": metrics}, indent=2)


@app.local_entrypoint()
def main(
    smoke_test: bool = False,
    disable_finbert: bool = False,
    disable_roberta: bool = False,
    disable_qwen: bool = False,
):
    call = run_full_comparison.spawn(
        smoke_test=smoke_test,
        enable_finbert=not disable_finbert,
        enable_roberta=not disable_roberta,
        enable_qwen=not disable_qwen,
    )
    print(f"Spawned Modal training call: {call.object_id}")
    print("Monitor with: modal app list")
    print(f"Artifacts volume: {VOLUME_NAME}")
