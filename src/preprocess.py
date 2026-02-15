"""
Preprocessing for time-to-payment model.

- build_features_from_assets(df): build the full feature table from df_assets_processed
  (only input required: df_assets_processed.parquet).
- build_features(path_assets, path_out=None): load parquet, run feature engineering, optionally save.
- prepare_x(df_sub, feature_list): build X for prediction (same as 3.0 Modeling).
"""
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd


# --- Derived columns from df_assets_processed (only) ---

def _ensure_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure time_to_payment, grace_days, payment_to_due, late_payment from date columns only."""
    df = df.copy()
    created = pd.to_datetime(df["created_at"], errors="coerce")
    due = pd.to_datetime(df["due_date"], errors="coerce")
    settled = pd.to_datetime(df["settled_at"], errors="coerce")
    ref = pd.to_datetime(df["reference_date"], errors="coerce") if "reference_date" in df.columns else due

    if "payment_to_due" not in df.columns:
        df["payment_to_due"] = (due - settled).dt.days
    if "time_to_payment" not in df.columns:
        df["time_to_payment"] = (settled - created).dt.days
    if "grace_days" not in df.columns:
        df["grace_days"] = (due - created).dt.days
    if "late_payment" not in df.columns:
        df["late_payment"] = (
            (df["payment_to_due"] < 0)
            | (df["settled_at"].isna() & (ref > due))
        )
    return df


# --- Behavior features (buyer, no leakage) ---

def _buyer_behavior_fast(g: pd.DataFrame, window_days: int, suffix: str) -> pd.DataFrame:
    """Per-buyer group: prev assets, paid count, late count, avg time-to-payment in window (previous rows only)."""
    g = g.sort_values("_created_ts")
    n = len(g)
    t = g["_created_ts"].values.astype("datetime64[ns]")
    t_ns = t.view(np.int64)
    win_ns = pd.Timedelta(days=window_days).value
    L = np.searchsorted(t_ns, t_ns - win_ns, side="left")
    settled = np.asarray(g["settled_at"].notna(), dtype=np.float64)
    late = (
        np.asarray(g["late_payment"].fillna(False).astype(int), dtype=np.float64)
        if "late_payment" in g.columns
        else np.zeros(n)
    )
    ttp = np.asarray(g["time_to_payment_days"].fillna(0), dtype=np.float64)
    fv = np.asarray(g["face_value"].fillna(0), dtype=np.float64) if "face_value" in g.columns else np.zeros(n)
    cum_s = np.concatenate([[0], np.cumsum(settled)])
    cum_l = np.concatenate([[0], np.cumsum(late)])
    cum_ttp = np.concatenate([[0], np.cumsum(settled * ttp)])
    cum_fv = np.concatenate([[0], np.cumsum(fv)])
    prev = np.maximum(0, np.arange(n) - L)
    paid = (cum_s[np.arange(n)] - cum_s[L]).astype(int)
    late_c = (cum_l[np.arange(n)] - cum_l[L]).astype(int)
    ttp_sum = cum_ttp[np.arange(n)] - cum_ttp[L]
    fv_sum = cum_fv[np.arange(n)] - cum_fv[L]
    paid_f = np.maximum(paid, 1e-10)
    prev_f = np.maximum(prev, 1e-10)
    avg_ttp = np.where(paid > 0, ttp_sum / paid_f, np.nan)
    avg_fv = np.where(prev > 0, fv_sum / prev_f, np.nan)
    return pd.DataFrame(
        {
            f"buyer_prev_assets_{suffix}": prev,
            f"buyer_paid_count_{suffix}": paid,
            f"buyer_late_count_{suffix}": late_c,
            f"buyer_avg_time_to_payment_{suffix}": avg_ttp,
            f"buyer_avg_face_value_{suffix}": avg_fv,
        },
        index=g.index,
    )


def build_features_from_assets(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build the full feature table from a dataframe with the schema of df_assets_processed.parquet.
    Requires only df_assets_processed (derived cols time_to_payment, grace_days, late_payment
    are computed from date columns if missing).
    """
    df = _ensure_derived_columns(df)

    date_cols = ["created_at", "due_date", "reference_date", "maturity_date", "settled_at", "quod_created_at"]
    for c in date_cols:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce")

    # Time features
    df["created_at_dow"] = df["created_at"].dt.dayofweek
    if "buyer_company_creation_date" in df.columns:
        df["buyer_company_creation_date"] = pd.to_datetime(df["buyer_company_creation_date"], errors="coerce")
        df["buyer_age_months"] = ((df["created_at"] - df["buyer_company_creation_date"]).dt.days // 30)

    # Categorical transformations
    if "buyer_state" in df.columns and "seller_state" in df.columns:
        df["same_state"] = (df["buyer_state"] == df["seller_state"]).astype(int).fillna(0)
        df = df.drop(columns=["buyer_state", "seller_state"], errors="ignore")

    size_order = {"MEI": 0, "Microempresa": 1, "Empresa de Pequeno Porte": 2, "Demais": 3}
    for side in ["buyer", "seller"]:
        col = f"{side}_company_size"
        ord_col = f"{side}_company_size_ord"
        if col in df.columns:
            df[ord_col] = df[col].map(size_order).fillna(-1).astype(int)
            df = df.drop(columns=[col], errors="ignore")
        col = f"{side}_is_mei"
        int_col = f"{side}_is_mei_int"
        if col in df.columns:
            df[int_col] = df[col].fillna(False).astype(int)
            df = df.drop(columns=[col], errors="ignore")
        col = f"{side}_company_status"
        active_col = f"{side}_is_active"
        if col in df.columns:
            df[active_col] = (df[col].astype(str).str.lower().str.contains("ativa", na=False)).astype(int)
            df = df.drop(columns=[col], errors="ignore")

    bins = [
        -np.inf, -365, 0, 7, 15, 30, 60, 120, 365, np.inf,
    ]
    labels = [
        "<-1y", "-1y-0d", "1-7d", "8-15d", "16-30d", "31-60d", "61-120d", "121-365d", ">1y",
    ]
    df["grace_days_bucket"] = pd.cut(df["grace_days"], bins=bins, labels=labels)
    df = df.drop(columns=["grace_days"], errors="ignore")

    # Target and settled flag
    df["time_to_payment_days"] = df["time_to_payment"]
    df["is_settled"] = df["settled_at"].notna().astype(int)

    # Behavior features (30d, 60d, 120d)
    df["_created_ts"] = pd.to_datetime(df["created_at"])
    behavior_cols = [
        c for c in df.columns
        if ("prev_assets" in c or "paid_count" in c or "late_count" in c or "avg_time_to_payment" in c or "avg_face_value" in c)
        and ("30d" in c or "60d" in c or "120d" in c)
    ]
    df = df.drop(columns=behavior_cols, errors="ignore")
    df = df.reset_index(drop=True)

    for window_days, suffix in [(30, "30d"), (60, "60d"), (120, "120d")]:
        try:
            buyer_feat = df.groupby("buyer_tax_id", sort=False, group_keys=False).apply(
                lambda g: _buyer_behavior_fast(g, window_days, suffix), include_groups=False
            )
        except TypeError:
            buyer_feat = df.groupby("buyer_tax_id", sort=False, group_keys=False).apply(
                lambda g: _buyer_behavior_fast(g, window_days, suffix)
            )
        if isinstance(buyer_feat.index, pd.MultiIndex):
            buyer_feat = buyer_feat.droplevel(0)
        buyer_feat = buyer_feat.reindex(df.index)
        df = df.join(buyer_feat)

    df = df.drop(columns=["_created_ts"], errors="ignore")
    return df


def build_features(
    path_assets: Union[str, Path],
    path_out: Optional[Union[str, Path]] = None,
) -> pd.DataFrame:
    """
    Load df_assets_processed.parquet and build the feature table (same as notebook 2.0).
    Optionally save to path_out (e.g. datasets/df_features.parquet or datasets/processed/df_features.parquet).
    """
    path_assets = Path(path_assets)
    if not path_assets.exists():
        raise FileNotFoundError(f"Assets file not found: {path_assets}")
    df = pd.read_parquet(path_assets)
    df = build_features_from_assets(df)
    if path_out is not None:
        path_out = Path(path_out)
        path_out.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path_out)
    return df


def prepare_x(df_sub: pd.DataFrame, feature_list: list) -> pd.DataFrame:
    """
    Build X for prediction (same preprocessing as training). For new receivables.
    - Fill NaN: object/category -> "_missing_", numeric -> 0.
    - Label-encode non-numeric columns for LightGBM.
    """
    X = df_sub[feature_list].copy()
    for c in X.columns:
        if X[c].dtype in ("object", "category"):
            X[c] = X[c].astype(str).fillna("_missing_")
        else:
            X[c] = X[c].fillna(0)
    cat_cols = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    for c in cat_cols:
        X[c] = pd.Categorical(X[c].astype(str)).codes.astype(np.float32)
    return X.astype(np.float32)
