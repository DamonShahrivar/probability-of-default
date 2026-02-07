# Probability of Default – Klarna Pay Later Case

Predict **probability of default** for Klarna Pay Later loans using a YDF (Yggdrasil Decision Forests) model, with a leakage-free time-based split and a small FastAPI service to score loans.

- **Data fields**: [PROJECT_DATA_DICTIONARY.md](PROJECT_DATA_DICTIONARY.md)
- **1-pager (target, model, evaluation, underwriting)**: [SUMMARY.md](SUMMARY.md)
- **Raw data**: `data/mlcasestudy.csv`

---

## Quick start

```bash
uv sync
uv run pytest tests/ -v              # optional: run tests first
uv run pod-train --data data/mlcasestudy.csv
uv run pod-serve --model artifacts/model.pkl --preprocessor artifacts/preprocessor.pkl
# In another terminal:
curl -X POST http://127.0.0.1:8000/score -H "Content-Type: application/json" -d '[{"loan_id":"x","loan_issue_date":"2023-09-01","loan_amount":5000,"amount_outstanding_14d":0,"amount_outstanding_21d":0,"card_expiry_month":6,"card_expiry_year":2027,"existing_klarna_debt":0,"num_active_loans":0,"days_since_first_loan":-1,"new_exposure_7d":0,"new_exposure_14d":0,"num_confirmed_payments_3m":0,"num_confirmed_payments_6m":0,"num_failed_payments_3m":0,"num_failed_payments_6m":0,"num_failed_payments_1y":0,"amount_repaid_14d":0,"amount_repaid_1m":0,"amount_repaid_3m":0,"amount_repaid_6m":0,"amount_repaid_1y":0,"merchant_group":"Retail","merchant_category":"General"}]'
```

---

## Setup

- **Python**: 3.11
- **Package manager**: [uv](https://docs.astral.sh/uv/) (recommended)

```bash
# Clone and install
cd probability-of-default
uv sync
```

---

## 1. Train the model

Training reads the CSV, applies a **leakage-free time-based train/test split** (as in the exploration notebook), runs YDF Gradient Boosted Trees with **automatic hyperparameter tuning**, and writes artifacts plus **HTML evaluation reports** (metrics, ROC/PR curves, calibration, YDF analysis).

**Artifacts** are written to `--output-dir` (default: `artifacts/`).

```bash
# Default: writes to artifacts/ (model, preprocessor, reports)
uv run pod-train --data data/mlcasestudy.csv

# Custom output directory and report path
uv run pod-train --data data/mlcasestudy.csv --output-dir artifacts --report reports/eval.html

# Tuning and split options
uv run pod-train --data data/mlcasestudy.csv --num-trials 20 --pivot-quantile 0.8 --num-trees 200
```

**Outputs** (all under `--output-dir`, default `artifacts/`)

| Output | Description |
|--------|-------------|
| `model.pkl` | Trained YDF model (dill). |
| `preprocessor.pkl` | Feature pipeline for serving (dill). |
| `evaluation_report.html` | Test-set metrics: ROC AUC, PR-AUC, F1, Brier, ECE, confusion matrix, ROC/PR curves, reliability diagram. |
| `evaluation_report_ydf.html` | YDF model analysis: variable importance, partial dependence, SHAP (linked from main report). |

**Main options**

- `--data` – Path to training CSV (required).
- `--output-dir` – Directory for `model.pkl`, `preprocessor.pkl`, and reports (default: `artifacts`).
- `--report` – Path for the HTML evaluation report (default: `<output-dir>/evaluation_report.html`).
- `--num-trials` – Hyperparameter tuning trials (default: 30).
- `--pivot-quantile` – Quantile of `loan_issue_date` for the time split pivot (default: 0.8).
- `--num-trees` – Number of trees for the learner (default: 200).
- `--template` – Use a YDF template instead of tuning: `better_defaultv1` or `benchmark_rank1v1`.
- `--num-threads`, `--parallel-trials` – Tuning parallelism (defaults: inferred from CPU).

---

## 2. Serve the model

Load the saved model and preprocessor and expose a **score** endpoint. **Artifacts** are expected at the paths you pass (typically `artifacts/model.pkl` and `artifacts/preprocessor.pkl` after training).

**Default**: server binds to `127.0.0.1:8000`. Use `--host` and `--port` to change.

```bash
uv run pod-serve --model artifacts/model.pkl --preprocessor artifacts/preprocessor.pkl

# Bind all interfaces and custom port
uv run pod-serve --model artifacts/model.pkl --preprocessor artifacts/preprocessor.pkl --host 0.0.0.0 --port 8080
```

**Endpoints**

- **Health**: `GET /health` → `{"status": "ok"}`.
- **Score**: `POST /score` — body: JSON array of loan objects (same schema as training CSV; see [PROJECT_DATA_DICTIONARY.md](PROJECT_DATA_DICTIONARY.md)). Response: `{"predictions": [{"loan_id": "...", "probability_of_default": 0.12}, ...]}`.

**Example** (single loan; server must be running on default `127.0.0.1:8000`)

```bash
curl -X POST http://127.0.0.1:8000/score \
  -H "Content-Type: application/json" \
  -d '[{"loan_id": "abc", "loan_issue_date": "2023-09-01", "loan_amount": 5000, "amount_outstanding_14d": 0, "amount_outstanding_21d": 0, "card_expiry_month": 6, "card_expiry_year": 2027, "existing_klarna_debt": 0, "num_active_loans": 0, "days_since_first_loan": -1, "new_exposure_7d": 0, "new_exposure_14d": 0, "num_confirmed_payments_3m": 0, "num_confirmed_payments_6m": 0, "num_failed_payments_3m": 0, "num_failed_payments_6m": 0, "num_failed_payments_1y": 0, "amount_repaid_14d": 0, "amount_repaid_1m": 0, "amount_repaid_3m": 0, "amount_repaid_6m": 0, "amount_repaid_1y": 0, "merchant_group": "Retail", "merchant_category": "General"}]'
```

---

## Testing

The test suite covers artifacts, config, preprocessing, split, report, serve (FastAPI + prediction), train, and the serve CLI. Run:

```bash
uv run pytest tests/ -v
```

---

## Project layout

```
probability-of-default/
├── data/
│   └── mlcasestudy.csv          # Raw loan data
├── artifacts/                   # After pod-train: model.pkl, preprocessor.pkl, evaluation_report*.html
├── plots/                        # EDA / TFDV outputs (e.g. loan_timeline.html, tfdv_*.html)
├── src/probability_of_default/
│   ├── train.py                 # Training CLI (pod-train)
│   ├── config.py                # CLI config
│   ├── endpoint.py              # Serve CLI entry (pod-serve)
│   ├── serve.py                 # FastAPI app and prediction logic
│   ├── preprocessing.py        # Feature engineering pipeline
│   ├── split.py                 # Time-based train/test split
│   ├── report.py                # Evaluation report (metrics, calibration, YDF analysis)
│   └── artifacts.py             # Load/save model and preprocessor
├── notebooks/                    # Exploration & EDA
├── tests/                        # Pytest tests for src
├── PROJECT_DATA_DICTIONARY.md   # Field-level data details
├── SUMMARY.md                    # 1-pager: target, model, evaluation, underwriting
├── pyproject.toml
└── uv.lock
```
