# Time to Payment – Credix Challenge

Estimate **time to payment** (days from origination to settlement) for receivables using features known at origination. This supports capital efficiency, collections prioritization, and asset valuation at Credix/Credipay.

---

## Summary

- **Task:** Predict when a receivable will be paid (regression: days).
- **Approach:** LightGBM regressor on engineered features (no seller-specific features). Final and **production** model uses **24 features** (no seller), aligned across 3.0 Modeling, 4.0 Tunning, and `src/train_mlflow`.
- **Evaluation:** MAE, RMSE, R², median AE; validation split OOS + OOT; Optuna tuning minimizes RMSE on a held-out tune set.
- **Deliverables:** Code (EDA, feature engineering, modeling, tuning, policy), CSV of receivables with predicted time to payment, and this README as a short summary.

---

## Repository structure

```
credix_challenger/
├── README.md                 # This file
├── project_definition.txt    # Challenge brief
├── requirements.txt          # Python dependencies
├── utils/
│   └── feature_engineering.py    # Behavior-feature helpers (used by notebooks)
├── datasets/                 # Input/output data at project root
│   ├── raw/                  # (optional) Raw parquets
│   ├── processed/            # df_assets_processed.parquet (from 1.0)
│   └── df_features.parquet   # Feature table (from 2.0)
├── outputs/                  # Policy CSV and artifacts (after modeling / 5.0)
├── mlruns/                   # MLflow tracking (after train_mlflow or 5.0)
├── src/                      # Productization with MLflow
│   ├── __init__.py
│   ├── preprocess.py         # prepare_x() for inference
│   ├── train_mlflow.py       # Train 24-feature LGBM and log to MLflow
│   └── predict.py            # Load from MLflow and predict
└── notebooks/                # All notebooks (paths relative to project root)
    ├── 1.0 DataProcessing_and_eda.ipynb
    ├── 2.0 Feature Engineering.ipynb
    ├── 3.0 Modeling.ipynb    # Baseline, LGBM, final 24-feature model, SHAP
    ├── 3.1 Quod Test.ipynb
    ├── 4.0 Tunning.ipynb     # Optuna tuning for 24-feature LGBM
    └── 5.0 Policy Usage Example.ipynb   # Load model, predict, export CSV
```

---

## Methodology 

1. **Data:** Asset-level data + company data; only **settled** assets used for training; target = `time_to_payment_days`.
2. **Features:** Numeric + categorical (label-encoded); seller-related features excluded in the selected model; QUOD features excluded (instability / small impact).
3. **Train/val:** Time-based split (e.g. train until 2025-01-01, val = OOS + OOT after that).
4. **Model:** LGBM regressor **without seller features**; final model uses **24 features** (same set in 3.0 Modeling, 4.0 Tunning, and `src/train_mlflow`).
5. **Policy:** One function: given a dataframe of receivables (with the 24 feature columns), return predicted days; outputs CSV and a saved artifact for production-like use.

---

## Data preparation and filters

**Row-level filters :** Before building features, the assets data is cleaned in **1.0 DataProcessing_and_eda.ipynb**. We remove: 

**(1) Rows with null `created_at`** — assets without a creation date indicate data quality issues and cannot be used for time-based features or the target. 

**(2) Suspect of fraud** — rows where `buyer_tax_id` equals `seller_tax_id` (same entity on both sides) are excluded as suspect self-dealing or fraud. 

**(3) Chronologically invalid settlements** — we keep only rows where `settled_at` is null or `settled_at` ≥ `created_at` (no payment before the receivable existed), and where `settled_at` is null or `settled_at` ≤ `reference_date` (no use of settlement information that would not have been available at reference date). 

**(4) Companies created after the transaction** — when joining company data, companies whose creation date is after the asset’s `created_at` can be excluded or handled so that we do not use company attributes that did not exist at origination; the notebook applies this logic where relevant for consistency.

**Training sample:**

- Only **settled** assets are used for training: rows with non-null `settled_at` and non-null target `time_to_payment_days`. Unsettled receivables are not used as training labels.
- Time-based splits: train period (e.g. created_at before 2025-01-01), validation = OOS (20% of train period) + OOT (created_at from 2025-01-01 to 2025-05-01). No row is dropped by date for “data removal” — only the train/val/test assignment changes.

**Columns removed:**

| Removed | Reason |
|--------|--------|
| `asset_id`, `invoice_id`, `buyer_tax_id`, `seller_tax_id` | Identifiers; not predictive. |
| `settled_at`, `created_at`, `due_date`, `maturity_date`, `reference_date`, `quod_created_at` | Raw dates; we use derived features (e.g. `grace_days_bucket`, `created_at_dow`, behavior windows) instead. |
| `time_to_payment`, `time_to_payment_days`, `payment_to_due`, `has_leakege` | Target or post-settlement info; would leak the outcome. |
| `seller_company_status_date`, `seller_company_creation_date`, `buyer_company_status_date`, `buyer_company_creation_date` | Raw dates; company age is captured via `buyer_age_months` (and similar) where used. |
| `seller_main_cnae_description`, `buyer_main_cnae_description`, `seller_city`, `buyer_city`, `seller_zipcode`, `buyer_zipcode` | Long text / high cardinality; not used as direct features. |
| `buyer_main_cnae` | Excluded after experimentation (see *Features* below). |
| `is_settled` | Redundant for training (we already filter to settled-only); not needed as input for prediction. |
| `buyer_quod_score`, `buyer_presumed_revenue` (QUOD) | Low representation over time and instability; excluded until data quality is understood. |

**Intermediate data removed in feature engineering:**

- `grace_days` is dropped after creating `grace_days_bucket` (see *Features*).
- Temporary behavior columns and `_created_ts` are dropped after building rolling features.
- Optional: `buyer_state` / `seller_state` dropped in 2.0 in favor of `same_state` where applicable.

---

## Features

**Final 24 features (no seller):** face_value, buyer_age_months; buyer behavior over 30d/60d/120d (prev_assets, paid_count, late_count, avg_time_to_payment, avg_face_value); buyer_legal_nature; **grace_days_bucket**; buyer_is_active, buyer_is_mei_int, buyer_company_size_ord; same_state; created_at_dow. All are known at or before origination; behavior features use only **previous** rows (same buyer, earlier created_at) to avoid leakage.

**Why not use CNAE and grace_days directly?**

- **Grace days:** We use **grace_days_bucket** (binned from `grace_days`) instead of raw days. Binning (e.g. &lt;-1y, -1y–0d, 1–7d, 8–15d, …, &gt;1y) reduces sensitivity to exact values, handles skew and outliers (e.g. negative or very large grace periods), and gives interpretable categories for policy and SHAP. The model sees a single categorical feature rather than a continuous scale that can overfit.
- **CNAE:** We do **not** use `buyer_main_cnae` (code) or `buyer_main_cnae_description` (long text) in the final model. The code was excluded after experimentation (e.g. high cardinality, sparse levels, or limited gain). The free-text description is unsuitable as a direct feature. Other company-level signal is captured via **buyer_legal_nature**, company size, and behavior; seller CNAE/description are also excluded. So “why not CNAE directly” is: we avoid raw CNAE code/description for stability and simplicity; legal_nature and behavior fill a similar role without the drawbacks.

---

## How to run

### 1. Environment

```bash
python -m venv .venv
source .venv/bin/activate   # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
```

### 2. Data and features

- Place raw data in `datasets/` or `datasets/raw/` (e.g. `df_assets.parquet`, `df_company_data.parquet`, `df_quod.parquet`).
- Open and run notebooks from **`notebooks/`**. Each notebook sets the project root (parent of `notebooks/`) so that `datasets/`, `outputs/`, and `mlruns/` are at the repo root.
- Run **1.0 DataProcessing_and_eda.ipynb** → writes `datasets/processed/df_assets_processed.parquet`.
- Run **2.0 Feature Engineering.ipynb** → reads processed assets, writes `datasets/df_features.parquet` (or `datasets/processed/df_features.parquet`).

### 3. Modeling and policy (notebooks)

- **notebooks/3.0 Modeling.ipynb:** Trains baselines and LGBM (with/without seller); final model is **24-feature LGBM** (no seller); evaluates, runs SHAP; policy CSV goes to `outputs/`.
- **notebooks/4.0 Tunning.ipynb:** Optuna tuning for the **24-feature** LGBM (minimize RMSE on val_tune).

### 4. Policy usage example (notebook)

**notebooks/5.0 Policy Usage Example.ipynb** loads the model from MLflow, scores receivables, and exports the CSV to `outputs/`. It can train the model automatically if no MLflow run exists.

### 5. Productization with MLflow (src)

Train and log the 24-feature LGBM to MLflow, then load and predict:

```bash
# From repo root
python -m src.train_mlflow --data-path datasets/df_features.parquet
# Or use assets: --data-path datasets/processed/df_assets_processed.parquet (features built automatically)

# Predict using the latest logged model
python -m src.predict --data-path datasets/df_features.parquet --output-path outputs/predictions.csv
```

See `src/README` (or docstrings in `train_mlflow.py` / `predict.py`) for more options (e.g. `--run-id`, `--model-uri`).

---


## Performance metrics and scenarios

**Metrics (indicative):**

- **Baseline (mean):** MAE ~23 days, RMSE ~30.6 days.
- **Final model (LGBM 24 features, no seller):** MAE ~6.2–7.4 days, RMSE ~13.7–14.1 days on validation (depending on split and tuning).
- **Optuna-tuned 24-feature (4.0 Tunning):** Test MAE ~7.0, Test RMSE ~14.0; slight improvement over fixed hyperparameters.

Evaluation uses **MAE** and **RMSE** as primary metrics; **R²** and **median AE** are also reported. Tuning uses a dedicated **val_tune** set; final evaluation uses a held-out **test** set (OOS + OOT).

**Scenarios compared (validation, 3.0 Modeling):**

| Scenario | MAE (days) | RMSE (days) | R² |
|----------|------------|-------------|-----|
| Mean (baseline) | 23.06 | 30.65 | -0.02 |
| Linear regression | 23.02 | 30.58 | -0.01 |
| LGBM classifier (bucketized) | 7.63 | 16.74 | 0.70 |
| LGBM regressor w/ seller features | 6.65 | 13.70 | 0.80 |
| **LGBM regressor w/o seller features (chosen)** | **6.67** | **13.71** | **0.80** |
| LGBM drop high-corr + IQR cap | 6.83 | 14.26 | 0.78 |

The selected production model is **LGBM regressor without seller features** (24 features): similar performance to the with-seller version, with better portability across portfolios.

**RMSE over time**

RMSE (and MAE) are computed per time period (e.g. by month) on validation (OOS and OOT) with bootstrap uncertainty. The plot is produced in **3.0 Modeling.ipynb** (section *MAE and RMSE over time*); the notebook saves it to `docs/rmse_over_time.png` when you run that section.

![RMSE over time (OOS + OOT)](docs/rmse_over_time.png)

---

## Business impact

- **Capital & liquidity:** Better forecasts of when cash lands improve planning.
- **Collections:** Prioritize by predicted delay or risk.
- **Valuation:** Time-to-payment feeds into discounting and asset pricing.

The model is interpretable (SHAP on the 24 features) and avoids seller-specific levers for a more portable policy across portfolios.
