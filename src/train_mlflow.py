"""
Train the time-to-payment LGBM (24 features, no seller) and log model + artifacts to MLflow.
Same feature set as final model in 3.0 Modeling / 4.0 Tunning.
Usage:
  python -m src.train_mlflow --data-path datasets/df_features.parquet
  python -m src.train_mlflow --data-path datasets/df_features.parquet --experiment-name time-to-payment
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error

import mlflow
import mlflow.lightgbm

TARGET = "time_to_payment_days"
TRAIN_START = "2023-01-01"
TRAIN_END = "2025-01-01"
VAL_END = "2025-05-01"

EXCLUDE = {
    "asset_id", "invoice_id", "buyer_tax_id", "seller_tax_id",
    "settled_at", "created_at", "due_date", "maturity_date", "reference_date", "quod_created_at",
    "time_to_payment", TARGET, "payment_to_due", "has_leakege",
    "seller_company_status_date", "seller_company_creation_date", "buyer_company_status_date", "buyer_company_creation_date",
    "seller_main_cnae_description", "buyer_main_cnae_description", "seller_city", "buyer_city", "seller_zipcode", "buyer_zipcode", "is_settled",
    "buyer_main_cnae",
}
QUOD_FEATURES = ["buyer_quod_score", "buyer_presumed_revenue"]
CATEGORICAL_TRANSFORMED = [
    "buyer_is_active", "seller_is_active", "buyer_is_mei_int", "seller_is_mei_int",
    "buyer_company_size_ord", "seller_company_size_ord", "same_state", "created_at_dow",
]

DEFAULT_PARAMS = {
    "n_estimators": 300,
    "max_depth": 8,
    "learning_rate": 0.05,
    "num_leaves": 64,
    "min_child_samples": 50,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42,
    "verbosity": -1,
}


def _prepare_xy(df_sub: pd.DataFrame, feature_list: list):
    """Build X and y for training (same as 3.0 Modeling)."""
    X = df_sub[feature_list].copy()
    for c in X.columns:
        if X[c].dtype in ("object", "category"):
            X[c] = X[c].astype(str).fillna("_missing_")
        else:
            X[c] = X[c].fillna(0)
    cat_cols = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    for c in cat_cols:
        X[c] = pd.Categorical(X[c].astype(str)).codes.astype(np.float32)
    y = df_sub[TARGET].values
    return X.astype(np.float32), y


def _get_feature_cols_no_seller(df: pd.DataFrame) -> list:
    exclude = EXCLUDE | set(QUOD_FEATURES)
    object_feat = [c for c in df.select_dtypes(include=["object", "category"]).columns if c not in exclude]
    object_feat += [c for c in CATEGORICAL_TRANSFORMED if c in df.columns]
    numeric_feat = [c for c in df.select_dtypes(include=[np.number]).columns if c not in exclude and c not in object_feat]
    all_feat = numeric_feat + object_feat
    return [c for c in all_feat if "seller" not in c.lower()]


def main():
    parser = argparse.ArgumentParser(description="Train 24-feature time-to-payment LGBM and log to MLflow")
    parser.add_argument("--data-path", type=str, default="datasets/df_features.parquet", help="Path to df_features.parquet")
    parser.add_argument("--experiment-name", type=str, default="time-to-payment", help="MLflow experiment name")
    parser.add_argument("--tracking-uri", type=str, default=None, help="MLflow tracking URI (default: ./mlruns)")
    args = parser.parse_args()

    if args.tracking_uri:
        mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(args.experiment_name)

    path = Path(args.data_path)
    if not path.exists():
        raise FileNotFoundError(f"Data not found: {path}")
    df = pd.read_parquet(path)

    # If this is assets (no time_to_payment_days), build the feature table first
    if TARGET not in df.columns:
        from src.preprocess import build_features_from_assets
        df = build_features_from_assets(df)
        if TARGET not in df.columns:
            raise KeyError(
                f"Data has no '{TARGET}' column. "
                "Pass the feature table (df_features.parquet from notebook 2.0) or df_assets_processed.parquet."
            )

    # Train set: settled only
    train_df = df.loc[df["settled_at"].notna()].copy()
    train_df = train_df.loc[train_df[TARGET].notna()]
    train_df = train_df.sort_values("created_at")

    train_mask = (train_df["created_at"] >= TRAIN_START) & (train_df["created_at"] < TRAIN_END)
    val_mask = (train_df["created_at"] >= TRAIN_END) & (train_df["created_at"] < VAL_END)
    train_period = train_df[train_mask]
    val_df = train_df[val_mask]
    train_sub, _ = train_test_split(train_period, test_size=0.2, random_state=42)

    feature_cols_no_seller = _get_feature_cols_no_seller(train_df)
    X_tr, y_tr = _prepare_xy(train_sub, feature_cols_no_seller)
    X_val, y_val = _prepare_xy(val_df, feature_cols_no_seller)

    with mlflow.start_run(run_name="lgbm_24feat") as run:
        mlflow.log_params({f"param_{k}": v for k, v in DEFAULT_PARAMS.items()})
        mlflow.log_param("feature_list", json.dumps(feature_cols_no_seller))
        mlflow.log_param("n_features", len(feature_cols_no_seller))

        model = lgb.LGBMRegressor(**DEFAULT_PARAMS)
        model.fit(X_tr, y_tr)

        y_pred_val = model.predict(X_val)
        mae = mean_absolute_error(y_val, y_pred_val)
        rmse = np.sqrt(mean_squared_error(y_val, y_pred_val))
        mlflow.log_metrics({"val_MAE": mae, "val_RMSE": rmse})

        # Log feature list as artifact so predict can load it (must be named feature_list.json)
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "feature_list.json"
            with open(path, "w") as f:
                json.dump(feature_cols_no_seller, f, indent=2)
            mlflow.log_artifact(str(path), artifact_path="")

        mlflow.lightgbm.log_model(model, artifact_path="model", registered_model_name="time_to_payment_lgbm")

    print(f"Run ID: {run.info.run_id}")
    print(f"Val MAE: {mae:.4f}, Val RMSE: {rmse:.4f}")
    print(f"Features ({len(feature_cols_no_seller)}):", feature_cols_no_seller)


if __name__ == "__main__":
    main()
