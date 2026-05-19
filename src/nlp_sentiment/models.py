from __future__ import annotations

import gc
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC, SVC

from .config import PipelineConfig
from .preprocessing import LABELS, classical_text, normalize_label
from .reporting import evaluate_predictions


def train_tfidf_svm(train_df: pd.DataFrame, test_df: pd.DataFrame, config: PipelineConfig) -> dict[str, object]:
    model = Pipeline(
        [
            ("tfidf", TfidfVectorizer(preprocessor=classical_text, ngram_range=(1, 2), max_features=config.tfidf_max_features)),
            ("clf", LinearSVC(class_weight="balanced", random_state=config.seed)),
        ]
    )
    model.fit(train_df["text"], train_df["label"])
    pred = model.predict(test_df["text"]).tolist()
    model_dir = config.artifact_dir / "tfidf_svm"
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_dir / "model.joblib")
    return evaluate_predictions("tfidf_svm", test_df["label"].tolist(), pred, test_df, config.artifact_dir)


def train_tfidf_random_forest(train_df: pd.DataFrame, test_df: pd.DataFrame, config: PipelineConfig) -> dict[str, object]:
    model = Pipeline(
        [
            ("tfidf", TfidfVectorizer(preprocessor=classical_text, ngram_range=(1, 2), max_features=config.tfidf_max_features)),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=config.random_forest_estimators,
                    class_weight="balanced_subsample",
                    random_state=config.seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    model.fit(train_df["text"], train_df["label"])
    pred = model.predict(test_df["text"]).tolist()
    model_dir = config.artifact_dir / "tfidf_random_forest"
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_dir / "model.joblib")
    return evaluate_predictions("tfidf_random_forest", test_df["label"].tolist(), pred, test_df, config.artifact_dir)


def train_finbert_svm(train_df: pd.DataFrame, test_df: pd.DataFrame, config: PipelineConfig) -> dict[str, object]:
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(config.finbert_model_name)
    encoder = AutoModel.from_pretrained(config.finbert_model_name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder.to(device)
    encoder.eval()

    train_embeddings = _embed_texts(train_df["text"].tolist(), tokenizer, encoder, device, config.roberta_batch_size, config.roberta_max_length)
    test_embeddings = _embed_texts(test_df["text"].tolist(), tokenizer, encoder, device, config.roberta_batch_size, config.roberta_max_length)
    clf = SVC(kernel="linear", class_weight="balanced", probability=False, random_state=config.seed)
    clf.fit(train_embeddings, train_df["label"])
    pred = clf.predict(test_embeddings).tolist()

    model_dir = config.artifact_dir / "finbert_svm"
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, model_dir / "svm.joblib")
    np.save(model_dir / "test_embeddings.npy", test_embeddings)
    del encoder
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return evaluate_predictions("finbert_svm", test_df["label"].tolist(), pred, test_df, config.artifact_dir)


def _embed_texts(texts, tokenizer, encoder, device, batch_size: int, max_length: int) -> np.ndarray:
    import torch
    from tqdm.auto import tqdm

    vectors = []
    with torch.no_grad():
        for start in tqdm(range(0, len(texts), batch_size), desc="Embedding texts"):
            batch = texts[start : start + batch_size]
            encoded = tokenizer(batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
            encoded = {k: v.to(device) for k, v in encoded.items()}
            outputs = encoder(**encoded)
            mask = encoded["attention_mask"].unsqueeze(-1)
            pooled = (outputs.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            vectors.append(pooled.detach().cpu().numpy())
    return np.vstack(vectors)


def train_roberta(train_df: pd.DataFrame, test_df: pd.DataFrame, config: PipelineConfig) -> dict[str, object]:
    import torch
    from datasets import Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, Trainer, TrainingArguments

    label_to_id = {label: i for i, label in enumerate(LABELS)}
    id_to_label = {i: label for label, i in label_to_id.items()}
    tokenizer = AutoTokenizer.from_pretrained(config.roberta_model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        config.roberta_model_name,
        num_labels=len(LABELS),
        id2label=id_to_label,
        label2id=label_to_id,
        ignore_mismatched_sizes=True,
    )

    def prepare(df: pd.DataFrame) -> Dataset:
        data = pd.DataFrame({"text": df["text"].tolist(), "label": [label_to_id[x] for x in df["label"]]})
        ds = Dataset.from_pandas(data, preserve_index=False)
        return ds.map(lambda x: tokenizer(x["text"], truncation=True, max_length=config.roberta_max_length), batched=True)

    train_ds = prepare(train_df)
    test_ds = prepare(test_df)
    output_dir = config.artifact_dir / "indo_roberta"
    args = TrainingArguments(
        output_dir=str(output_dir / "trainer"),
        learning_rate=config.roberta_learning_rate,
        per_device_train_batch_size=config.roberta_batch_size,
        per_device_eval_batch_size=config.roberta_batch_size,
        num_train_epochs=config.roberta_epochs if not config.smoke_test else 0.1,
        max_steps=8 if config.smoke_test else -1,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=False,
        report_to=[],
        seed=config.seed,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=test_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
    )
    trainer.train()
    predictions = trainer.predict(test_ds)
    pred_ids = np.argmax(predictions.predictions, axis=-1)
    pred = [id_to_label[int(i)] for i in pred_ids]
    trainer.save_model(str(output_dir / "model"))
    tokenizer.save_pretrained(str(output_dir / "model"))
    del model, trainer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return evaluate_predictions("indo_roberta", test_df["label"].tolist(), pred, test_df, config.artifact_dir)


def run_qwen_benchmark(test_df: pd.DataFrame, config: PipelineConfig) -> dict[str, object]:
    import torch
    from tqdm.auto import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    quant = BitsAndBytesConfig(load_in_4bit=True) if torch.cuda.is_available() else None
    tokenizer = AutoTokenizer.from_pretrained(config.qwen_model_name)
    model = AutoModelForCausalLM.from_pretrained(
        config.qwen_model_name,
        device_map="auto",
        quantization_config=quant,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    )

    predictions: list[str] = []
    for text in tqdm(test_df["text"].tolist(), desc="Qwen benchmark"):
        prompt = _qwen_prompt(text[: config.qwen_max_input_chars])
        encoded = tokenizer.apply_chat_template(prompt, add_generation_prompt=True, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(encoded, max_new_tokens=config.qwen_max_new_tokens, do_sample=False)
        generated = tokenizer.decode(out[0][encoded.shape[-1] :], skip_special_tokens=True)
        predictions.append(_parse_qwen_label(generated))
    return evaluate_predictions("qwen_benchmark", test_df["label"].tolist(), predictions, test_df, config.artifact_dir)


def _qwen_prompt(text: str) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": "Kamu adalah ahli sentimen saham ritel Indonesia. Jawab hanya satu kata: Positif, Negatif, atau Netral.",
        },
        {"role": "user", "content": f"Tentukan sentimen komentar Stockbit ini:\n{text}"},
    ]


def _parse_qwen_label(value: str) -> str:
    normalized = normalize_label(value.strip().split()[0] if value.strip() else "")
    if normalized:
        return normalized
    lower = value.lower()
    for label in LABELS:
        if label.lower() in lower:
            return label
    return "Netral"
