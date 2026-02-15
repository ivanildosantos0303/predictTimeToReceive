"""
Load the time-to-payment model from MLflow and predict on a dataframe.
Usage:
  python -m src.predict --data-path datasets/df_features.parquet --output-path outputs/predictions.csv
  python -m src.predict --model-uri mlruns/0/<run_id>/artifacts/model --data-path datasets/df_features.parquet
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import mlflow
import mlflow.lightgbm
from mlflow.exceptions import MlflowException

from src.preprocess import prepare_x


def _get_feature_list_from_run(client, run_id: str) -> list:
    """Load feature_list from run: artifact feature_list.json, or fallback to param 'feature_list' (JSON string)."""
    try:
        art = client.download_artifacts(run_id, "feature_list.json")
        with open(art) as f:
            return json.load(f)
    except MlflowException:
        pass
    run = client.get_run(run_id)
    params = run.data.params
    if "feature_list" in params:
        return json.loads(params["feature_list"])
    raise ValueError(f"Run {run_id} has no artifact 'feature_list.json' and no param 'feature_list'.")


def load_model_and_features(model_uri: str = None, run_id: str = None):
    """
    Load LGBM model and feature_list from MLflow.
    Either model_uri (e.g. runs:/<run_id>/model) or run_id (latest in experiment) must be set.
    """
    if model_uri:
        model = mlflow.lightgbm.load_model(model_uri)
        # Feature list: runs:/run_id/model -> download artifact; file path -> same dir as model
        if model_uri.startswith("runs:/"):
            parts = model_uri.split("/")
            rid = parts[1] if len(parts) > 2 else None
            if not rid:
                raise ValueError(f"Cannot get run_id from model_uri: {model_uri}")
            client = mlflow.MlflowClient()
            feature_list = _get_feature_list_from_run(client, rid)
        else:
            art = str(Path(model_uri).parent / "feature_list.json")
            if not Path(art).exists():
                art = str(Path(model_uri).parent.parent / "feature_list.json")
            with open(art) as f:
                feature_list = json.load(f)
        return model, feature_list

    if run_id:
        model_uri = f"runs:/{run_id}/model"
        model = mlflow.lightgbm.load_model(model_uri)
        client = mlflow.MlflowClient()
        feature_list = _get_feature_list_from_run(client, run_id)
        return model, feature_list

    # Default: latest run in experiment
    exp = mlflow.get_experiment_by_name("time-to-payment")
    if not exp:
        raise ValueError("No MLflow experiment 'time-to-payment'. Run train_mlflow.py first.")
    runs = mlflow.search_runs(experiment_ids=[exp.experiment_id], order_by=["start_time DESC"], max_results=1)
    if runs.empty:
        raise ValueError("No runs in experiment 'time-to-payment'.")
    rid = runs.iloc[0]["run_id"]
    return load_model_and_features(run_id=rid)


def predict_time_to_payment(df: pd.DataFrame, model, feature_list: list) -> np.ndarray:
    """Predict time to payment (days) for each row. Returns array of non-negative days."""
    X = prepare_x(df, feature_list)
    pred = model.predict(X)
    return np.clip(pred, 0, None)


def main():
    parser = argparse.ArgumentParser(description="Predict time to payment using MLflow model")
    parser.add_argument("--data-path", type=str, required=True, help="Path to parquet with feature columns")
    parser.add_argument("--output-path", type=str, default=None, help="If set, write CSV with asset_id and predicted_time_to_payment_days")
    parser.add_argument("--model-uri", type=str, default=None, help="MLflow model URI (e.g. runs:/<run_id>/model)")
    parser.add_argument("--run-id", type=str, default=None, help="MLflow run ID (overrides default latest run)")
    parser.add_argument("--tracking-uri", type=str, default=None, help="MLflow tracking URI")
    args = parser.parse_args()

    if args.tracking_uri:
        mlflow.set_tracking_uri(args.tracking_uri)

    model, feature_list = load_model_and_features(model_uri=args.model_uri, run_id=args.run_id)
    df = pd.read_parquet(args.data_path)

    # Ensure we have the required columns
    missing = [c for c in feature_list if c not in df.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")

    pred_days = predict_time_to_payment(df, model, feature_list)

    if args.output_path:
        out = df[["asset_id"]].copy() if "asset_id" in df.columns else pd.DataFrame(index=df.index)
        if "invoice_id" in df.columns:
            out["invoice_id"] = df["invoice_id"].values
        out["predicted_time_to_payment_days"] = np.round(pred_days, 2)
        Path(args.output_path).parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(args.output_path, index=False)
        print(f"Wrote {len(out):,} predictions to {args.output_path}")

    return pred_days


if __name__ == "__main__":
    main()
