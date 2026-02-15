"""
Feature engineering helpers for behavior features (buyer and buyer-seller).
Used by feature_engineering.ipynb; can be imported for testing.
"""
import numpy as np
import pandas as pd


def buyer_behavior_fast(g: pd.DataFrame, window_days: int, suffix: str) -> pd.DataFrame:
    """Per-buyer group: prev assets, paid count, late count, avg time-to-payment in window (previous rows only).
    No leakage: cum_* use [0, cumsum(...)] so cum[i] - cum[L[i]] sums indices L[i]..i-1 only (current row i excluded)."""
    g = g.sort_values("_created_ts")
    n = len(g)
    t = g["_created_ts"].values.astype("datetime64[ns]")
    t_ns = t.view(np.int64)
    win_ns = pd.Timedelta(days=window_days).value
    L = np.searchsorted(t_ns, t_ns - win_ns, side="left")  # L[i] = first index in window; window = [L[i], i) → excludes row i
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


def buyer_seller_behavior_fast(g: pd.DataFrame, window_days: int, suffix: str) -> pd.DataFrame:
    """Per (buyer, seller) group: prev assets, avg time-to-payment in window (previous rows only).
    Same no-leak indexing: cum[i] - cum[L[i]] excludes current row i."""
    g = g.sort_values("_created_ts")
    n = len(g)
    t = g["_created_ts"].values.astype("datetime64[ns]")
    t_ns = t.view(np.int64)
    win_ns = pd.Timedelta(days=window_days).value
    L = np.searchsorted(t_ns, t_ns - win_ns, side="left")
    settled = np.asarray(g["settled_at"].notna(), dtype=np.float64)
    ttp = np.asarray(g["time_to_payment_days"].fillna(0), dtype=np.float64)
    fv = np.asarray(g["face_value"].fillna(0), dtype=np.float64) if "face_value" in g.columns else np.zeros(n)
    cum_s = np.concatenate([[0], np.cumsum(settled)])
    cum_ttp = np.concatenate([[0], np.cumsum(settled * ttp)])
    cum_fv = np.concatenate([[0], np.cumsum(fv)])
    prev = np.maximum(0, np.arange(n) - L)
    paid = (cum_s[np.arange(n)] - cum_s[L]).astype(int)
    ttp_sum = cum_ttp[np.arange(n)] - cum_ttp[L]
    fv_sum = cum_fv[np.arange(n)] - cum_fv[L]
    paid_f = np.maximum(paid, 1e-10)
    prev_f = np.maximum(prev, 1e-10)
    avg_ttp = np.where(paid > 0, ttp_sum / paid_f, np.nan)
    avg_fv = np.where(prev > 0, fv_sum / prev_f, np.nan)
    return pd.DataFrame(
        {
            f"buyer_seller_prev_assets_{suffix}": prev,
            f"buyer_seller_avg_time_to_payment_{suffix}": avg_ttp,
            f"buyer_seller_avg_face_value_{suffix}": avg_fv,
        },
        index=g.index,
    )
