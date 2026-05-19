from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import PipelineConfig
from .preprocessing import LABELS, clean_text, normalize_label


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing CSV: {path}")
    return pd.read_csv(path)


def _standardize_frame(
    df: pd.DataFrame,
    text_col: str,
    label_col: str,
    source: str,
    numeric_label_map: dict[str, str] | None = None,
) -> pd.DataFrame:
    out = pd.DataFrame(
        {
            "text": df[text_col].fillna("").astype(str),
            "label": df[label_col].map(lambda value: normalize_label(value, numeric_label_map)),
            "source": source,
        }
    )
    if "symbol" in df.columns:
        out["symbol"] = df["symbol"].fillna("").astype(str)
    else:
        out["symbol"] = ""
    if "stream_id" in df.columns:
        out["row_id"] = df["stream_id"].astype(str)
    else:
        out["row_id"] = [f"{source}-{i}" for i in range(len(out))]
    out["clean_text"] = out["text"].map(clean_text)
    out = out[out["label"].isin(LABELS)]
    out = out[out["clean_text"].str.len() > 0]
    return out.drop_duplicates(subset=["clean_text", "label"]).reset_index(drop=True)


def load_training_corpora(config: PipelineConfig) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for name, path in config.training_files.items():
        df = _read_csv(path)
        if name == "master":
            text_col = "clean_text" if "clean_text" in df.columns else "text"
            frames.append(_standardize_frame(df, text_col, "label", name))
        elif name == "cnbc":
            frames.append(_standardize_frame(df, "judul", "sentimen", name))
        elif name == "idsmsa":
            frames.append(_standardize_frame(df, "Sentence", "Sentiment", name))
        else:
            raise ValueError(f"Unknown training corpus key: {name}")
    frames.extend(load_huggingface_corpora(config))
    if not frames:
        raise ValueError("No training corpora configured.")
    return pd.concat(frames, ignore_index=True).drop_duplicates(subset=["clean_text", "label"])


def load_huggingface_corpora(config: PipelineConfig) -> list[pd.DataFrame]:
    frames: list[pd.DataFrame] = []
    for spec in config.huggingface_datasets:
        text_col = spec.get("text_col", "text")
        label_col = spec.get("label_col", "label")
        numeric_label_map = {str(k): v for k, v in spec.get("label_map", {}).items()}
        if "raw_files" in spec:
            source = spec.get("name", "huggingface_raw")
            delimiter = spec.get("delimiter", ",")
            for split, url in spec["raw_files"].items():
                df = pd.read_csv(
                    url,
                    sep=delimiter,
                    header=None if spec.get("header", True) is False else "infer",
                    names=spec.get("columns"),
                )
                frames.append(_standardize_frame(df, text_col, label_col, f"{source}_{split}", numeric_label_map))
            continue

        from datasets import load_dataset

        dataset_name = spec["dataset"]
        subset = spec.get("config")
        splits = spec.get("splits", ["train"])
        source = spec.get("name", dataset_name.replace("/", "_"))

        for split in splits:
            ds = load_dataset(
                dataset_name,
                subset,
                split=split,
            )
            df = ds.to_pandas()
            frames.append(_standardize_frame(df, text_col, label_col, f"{source}_{split}", numeric_label_map))
    return frames


def load_target_stockbit(config: PipelineConfig) -> pd.DataFrame:
    frames = []
    for path in config.target_files:
        symbol = path.stem.split("_")[0]
        df = _read_csv(path)
        if "symbol" not in df.columns:
            df["symbol"] = symbol
        frames.append(_standardize_frame(df, "content", "label", f"stockbit_{symbol}"))
    if not frames:
        raise ValueError("No target Stockbit files configured.")
    return pd.concat(frames, ignore_index=True).drop_duplicates(subset=["clean_text", "label"])


def build_train_test(config: PipelineConfig) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    target = load_target_stockbit(config)
    external_train = load_training_corpora(config)

    if config.smoke_test:
        target = _balanced_sample(target, config.smoke_rows, config.seed)
        external_train = _balanced_sample(external_train, config.smoke_rows * 2, config.seed)

    target_train, target_test = train_test_split(
        target,
        test_size=config.test_size,
        random_state=config.seed,
        stratify=target["label"],
    )
    train_df = pd.concat([external_train, target_train], ignore_index=True)
    train_df = train_df.drop_duplicates(subset=["clean_text", "label"]).reset_index(drop=True)
    test_df = target_test.reset_index(drop=True)

    summary = {
        "train_rows": int(len(train_df)),
        "target_test_rows": int(len(test_df)),
        "target_rows": int(len(target)),
        "train_label_distribution": train_df["label"].value_counts().to_dict(),
        "test_label_distribution": test_df["label"].value_counts().to_dict(),
        "test_symbol_distribution": test_df["symbol"].value_counts().to_dict(),
    }
    config.artifact_dir.mkdir(parents=True, exist_ok=True)
    (config.artifact_dir / "data_summary.json").write_text(json.dumps(summary, indent=2))
    train_df.to_csv(config.artifact_dir / "train_split.csv", index=False)
    test_df.to_csv(config.artifact_dir / "test_split.csv", index=False)
    return train_df, test_df, summary


def _balanced_sample(df: pd.DataFrame, max_rows: int, seed: int) -> pd.DataFrame:
    if len(df) <= max_rows:
        return df
    per_label = max(1, max_rows // len(LABELS))
    sampled = pd.concat(
        [
            group.sample(min(len(group), per_label), random_state=seed)
            for _, group in df.groupby("label", sort=False)
        ],
        ignore_index=False,
    )
    if len(sampled) < max_rows:
        remainder = df.drop(sampled.index, errors="ignore")
        sampled = pd.concat(
            [sampled, remainder.sample(min(len(remainder), max_rows - len(sampled)), random_state=seed)]
        )
    return sampled.sample(frac=1, random_state=seed).reset_index(drop=True)
