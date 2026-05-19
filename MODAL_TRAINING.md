# Modal Training

This project now has a scriptable training path for the proposal's full model comparison.

## Local Smoke Test

Use this to validate data loading and the classical models locally:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
python3 -m nlp_sentiment.train_all --smoke-test --disable-finbert --disable-roberta --disable-qwen
```

## Modal Smoke Test

Authenticate Modal first if needed:

```bash
modal setup
```

Then run a remote smoke test:

```bash
modal run modal_train.py --smoke-test --disable-qwen
```

## Full Modal Run

```bash
modal run modal_train.py
```

Artifacts are written to the Modal volume:

```bash
modal volume ls
modal volume get indonesian-financial-sentiment-artifacts full_comparison ./modal_artifacts
```

The main summary files are `metrics_summary.csv`, `data_summary.json`, `sentiment_distribution_by_ticker.csv`, and each model's `classification_report.txt` and confusion matrix.

