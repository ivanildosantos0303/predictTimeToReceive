"""Unit tests for src.preprocess."""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.preprocess import (
    _ensure_derived_columns,
    build_features,
    build_features_from_assets,
    prepare_x,
)


# --- _ensure_derived_columns ---


def test_ensure_derived_columns_adds_time_to_payment_grace_days_late_payment():
    """Derived columns are computed from date columns when missing."""
    df = pd.DataFrame({
        "created_at": pd.to_datetime(["2024-01-01", "2024-01-05"]),
        "due_date": pd.to_datetime(["2024-02-01", "2024-02-05"]),
        "settled_at": pd.to_datetime(["2024-01-15", pd.NaT]),
        "reference_date": pd.to_datetime(["2024-03-01", "2024-03-01"]),
    })
    out = _ensure_derived_columns(df)
    assert "time_to_payment" in out.columns
    assert "grace_days" in out.columns
    assert "payment_to_due" in out.columns
    assert "late_payment" in out.columns
    # First row: settled 14 days after created
    assert out["time_to_payment"].iloc[0] == 14
    # Grace: due - created = 31 days
    assert out["grace_days"].iloc[0] == 31
    # Second row: not settled, reference > due → late
    assert bool(out["late_payment"].iloc[1]) is True


def test_ensure_derived_columns_does_not_overwrite_existing():
    """If columns already exist, they are left unchanged."""
    df = pd.DataFrame({
        "created_at": pd.to_datetime(["2024-01-01"]),
        "due_date": pd.to_datetime(["2024-02-01"]),
        "settled_at": pd.to_datetime(["2024-01-15"]),
        "reference_date": pd.to_datetime(["2024-03-01"]),
        "time_to_payment": [999],
    })
    out = _ensure_derived_columns(df)
    assert out["time_to_payment"].iloc[0] == 999


# --- prepare_x ---


def test_prepare_x_numeric_fillna_zero():
    """Numeric columns get NaN filled with 0."""
    df = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [10, 20, 30]})
    X = prepare_x(df, ["a", "b"])
    assert X["a"].iloc[1] == 0.0
    assert X.dtypes["a"] == np.float32


def test_prepare_x_categorical_fillna_missing_and_codes():
    """Object/category columns get '_missing_' and label-encoded to float."""
    df = pd.DataFrame({"cat": ["x", None, "y"], "num": [1, 2, 3]})
    X = prepare_x(df, ["cat", "num"])
    assert pd.api.types.is_numeric_dtype(X["cat"])
    assert X.shape == (3, 2)
    assert set(X["cat"].tolist()) <= set(range(3))  # codes 0,1,2 or similar


def test_prepare_x_raises_on_missing_column():
    """prepare_x raises if a feature is not in the dataframe."""
    df = pd.DataFrame({"a": [1, 2]})
    with pytest.raises(KeyError):
        prepare_x(df, ["a", "missing_col"])


# --- build_features_from_assets ---


def _minimal_assets_df(n=5) -> pd.DataFrame:
    """Minimal dataframe with schema expected by build_features_from_assets."""
    base = pd.to_datetime("2024-01-01")
    buyer_ids = (["111", "222"] * ((n // 2) + 1))[:n]
    return pd.DataFrame({
        "asset_id": [f"id-{i}" for i in range(n)],
        "buyer_tax_id": buyer_ids,
        "seller_tax_id": ["s1"] * n,
        "created_at": [base + pd.Timedelta(days=i * 10) for i in range(n)],
        "due_date": [base + pd.Timedelta(days=i * 10 + 30) for i in range(n)],
        "settled_at": [base + pd.Timedelta(days=i * 10 + 5) if i % 2 == 0 else pd.NaT for i in range(n)],
        "reference_date": [base + pd.Timedelta(days=100)] * n,
        "face_value": [100.0 * (i + 1) for i in range(n)],
    })


def test_build_features_from_assets_adds_derived_and_target():
    """build_features_from_assets adds time_to_payment_days, is_settled, grace_days_bucket, behavior cols."""
    df = _minimal_assets_df(5)
    out = build_features_from_assets(df)
    assert "time_to_payment_days" in out.columns
    assert "is_settled" in out.columns
    assert "grace_days_bucket" in out.columns
    assert "created_at_dow" in out.columns
    assert "grace_days" not in out.columns  # dropped after bucketing
    assert "buyer_prev_assets_30d" in out.columns
    assert "buyer_prev_assets_60d" in out.columns
    assert "buyer_prev_assets_120d" in out.columns
    assert "buyer_paid_count_30d" in out.columns
    assert "buyer_avg_time_to_payment_30d" in out.columns


def test_build_features_from_assets_optional_columns():
    """Optional columns (buyer_state, company_size, etc.) are handled when present."""
    df = _minimal_assets_df(3)
    df["buyer_state"] = ["SP", "SP", "RJ"]
    df["seller_state"] = ["SP", "RJ", "RJ"]
    df["buyer_company_size"] = ["MEI", "Microempresa", "Demais"]
    df["seller_company_size"] = ["Microempresa"] * 3
    df["buyer_is_mei"] = [True, False, False]
    df["seller_is_mei"] = [False] * 3
    df["buyer_company_status"] = ["Ativa", "Ativa", "Inativa"]
    df["seller_company_status"] = ["Ativa"] * 3
    df["buyer_company_creation_date"] = pd.to_datetime(["2020-01-01"] * 3)
    out = build_features_from_assets(df)
    assert "same_state" in out.columns
    assert "buyer_company_size_ord" in out.columns
    assert "buyer_is_mei_int" in out.columns
    assert "buyer_is_active" in out.columns
    assert "buyer_age_months" in out.columns


def test_build_features_from_assets_first_row_per_buyer_zero_prev():
    """First row per buyer has prev_assets 0 and paid_count 0 (no leakage)."""
    df = _minimal_assets_df(6)
    df["buyer_tax_id"] = ["A", "A", "A", "B", "B", "B"]
    out = build_features_from_assets(df)
    first_a = out.index[out["buyer_tax_id"] == "A"][0]
    first_b = out.index[out["buyer_tax_id"] == "B"][0]
    assert out.loc[first_a, "buyer_prev_assets_30d"] == 0
    assert out.loc[first_a, "buyer_paid_count_30d"] == 0
    assert out.loc[first_b, "buyer_prev_assets_30d"] == 0
    assert out.loc[first_b, "buyer_paid_count_30d"] == 0


# --- build_features (load + save) ---


def test_build_features_loads_and_returns_df():
    """build_features loads parquet and returns feature dataframe."""
    df = _minimal_assets_df(4)
    with tempfile.TemporaryDirectory() as tmp:
        path_assets = Path(tmp) / "assets.parquet"
        df.to_parquet(path_assets, index=False)
        out = build_features(path_assets)
    assert isinstance(out, pd.DataFrame)
    assert len(out) == 4
    assert "time_to_payment_days" in out.columns


def test_build_features_saves_when_path_out_given():
    """build_features saves parquet when path_out is set."""
    df = _minimal_assets_df(3)
    with tempfile.TemporaryDirectory() as tmp:
        path_assets = Path(tmp) / "assets.parquet"
        path_out = Path(tmp) / "out" / "features.parquet"
        df.to_parquet(path_assets, index=False)
        build_features(path_assets, path_out=path_out)
        assert path_out.exists()
        loaded = pd.read_parquet(path_out)
        assert "buyer_prev_assets_30d" in loaded.columns


def test_build_features_raises_when_file_missing():
    """build_features raises FileNotFoundError when assets path does not exist."""
    with pytest.raises(FileNotFoundError, match="not found"):
        build_features("/nonexistent/path/assets.parquet")
