# 1-Pager: Klarna Probability of Default

## 1. Target definition

**Goal:** Predict the **probability of default** for Pay Later loans (i.e. that the loan enters debt collection / write-off).

**Target:** Binary label `default = 1` if `amount_outstanding_21d > 0`, else `0`.  
**Rationale:** A loan is only known to have defaulted after the reminder period (14d + 7d). Unpaid amount after 21 days is the point at which Klarna treats the loan as in default (debt collection). Using this rule avoids label leakage: at inference we do not use `amount_outstanding_14d` or `amount_outstanding_21d` as features, since they are only observed after the fact.

**Default rate:** ~5–6% in the dataset (see exploration notebook and evaluation report).

---

## 2. Model and training

**Model:** YDF (Yggdrasil Decision Forests) **Gradient Boosted Trees** with **automatic hyperparameter tuning** (`RandomSearchTuner`, configurable number of trials). Chosen for interpretability, robustness to mixed feature types, and strong performance on tabular data.

**Why YDF (Yggdrasil Decision Forests)?** YDF is developed by Google Research and brings several advantages out of the box:

- **Hyperparameter templates:** Pre-configured sets of hyperparameters (e.g. `better_defaultv1`, `benchmark_rank1v1`) that are regularly updated with best-practice values from YDF benchmarks; these often outperform static defaults without extra tuning.
- **Extensive preprocessing and data support:** Native handling of numerical and categorical features via a dataspec; automatic inference of column semantics from Pandas (e.g. integers → numerical, strings → categorical); built-in handling of missing values (e.g. global/local imputation) and optional manual overrides, so minimal custom preprocessing is needed for the model itself.
- **Built-in tuner with conditional logic:** `RandomSearchTuner` supports conditional hyperparameter search spaces (e.g. when `growing_strategy=LOCAL` the tuner can optimize `max_depth`, while when `growing_strategy=BEST_FIRST_GLOBAL` it optimizes `max_num_nodes`), so only valid parameter combinations are tried; optional `automatic_search_space=True` lets the library define the search space for quick, good results.

**Training setup:**
- **Leakage-free split:** Time-based train/test split so that no future information is used for training. For a pivot date T (derived from the 80th percentile of `loan_issue_date` + 21 days), a loan is in the **train** set only if its outcome is observable by T (either the full 21-day window has passed, or the loan was repaid by 14 days so default=0 is known). **Test** set = remaining loans with observed outcomes. Implemented in `split.py`; logic matches the exploration notebook.
- **Preprocessing:** Feature engineering in `preprocessing.py`: date-derived features (e.g. issue/repayment/default day-of-week), data-quality flags (e.g. first-time customer with history, no active loans but existing debt). Exactly **27 model features**; forward-looking columns (`amount_outstanding_14d`, `amount_outstanding_21d`) are explicitly excluded and never passed to the model (`MODEL_FEATURE_COLUMNS`, `FORWARD_LOOKING_NON_FEATURES`).
- **Artifacts:** Training produces `model.pkl` (YDF model) and `preprocessor.pkl` (sklearn-style transformer) under an output directory (default `artifacts/`).

**How to train:** `uv run pod-train --data data/mlcasestudy.csv`. See `README.md` for options (`--num-trials`, `--pivot-quantile`, `--num-trees`, etc.).

---

## 3. Evaluation

**Metrics (test set):** The training pipeline writes an HTML evaluation report containing:
- **ROC AUC** and **PR-AUC** (average precision)
- **F1 score**
- **Brier score** and **Expected Calibration Error (ECE)** for probabilistic calibration
- **Confusion matrix**
- **ROC and Precision–Recall curves**
- **Reliability diagram (calibration curve):** bins predicted probabilities and plots mean predicted vs mean observed default rate per bin; a well-calibrated model lies near the diagonal (e.g. when the model predicts 10% PD, about 10% of those loans default). Lower Brier and ECE indicate better calibration. Underwriting can use this to trust that PD scores reflect actual risk when setting thresholds.

**YDF model analysis:** A separate HTML report (linked from the main one) provides variable importances, partial dependence plots, and SHAP-based analysis on a sample of the test set.

**Validation strategy:** Single time-based train/test split (no cross-validation). The split is transparent and documented in code and notebook; test set is strictly later in time so evaluation is not inflated by leakage.

**Reproducibility:** All steps are driven by the same preprocessing and split logic; dependencies and commands are in `pyproject.toml` and `README.md` (uv).

**Limitations:**  
- **Model performance:** The dataset is highly imbalanced (~5–6% default rate). Class imbalance was not addressed (e.g. no class weights, resampling, or threshold tuning), and the current model effectively predicts the majority class (no default) for almost all loans—as shown in the evaluation report confusion matrix (very few predicted positives, poor F1 and PR-AUC). This deliverable focused on repository structure, pipeline, API, and documentation rather than optimizing predictive performance; the model should be treated as a placeholder for underwriting workflows until retrained with imbalance handling and/or better tuning.  
- **Validation:** Single time-based split (no cross-validation); performance is conditional on the test period.  
- **API:** Input schema must match the training data (see `PROJECT_DATA_DICTIONARY.md`).

---

## 4. How underwriting can use the scores

**API:** A small **FastAPI** service loads the trained model and preprocessor and exposes:
- `POST /score`: request body = list of loan records (same schema as the training CSV). Response = list of `{"loan_id": ..., "probability_of_default": <float>}`.

**Usage:** Underwriting can use the returned **probability of default (PD)** per loan to:
- Apply **custom thresholds** (e.g. reject loans with PD above 0.15).
- Define **risk segments** (e.g. low / medium / high) and set different policies per segment.
- Combine PD with business rules and risk appetite (e.g. reject top 10% riskiest, or cap exposure by PD band).

The model outputs a **probability**, not a binary decision, so the team keeps full control over cut-offs and policies. Start the API with: `uv run pod-serve --model artifacts/model.pkl --preprocessor artifacts/preprocessor.pkl`. See `README.md` for host/port and an example `curl` call.
