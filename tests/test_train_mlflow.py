"""Unit tests for src.train_mlflow."""
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import lightgbm as lgb

from src.train_mlflow import (
    DEFAULT_PARAMS,
    TARGET,
    _get_feature_cols_no_seller,
    _prepare_xy,
)


# --- _prepare_xy ---


def test_prepare_xy_returns_x_and_y():
    """_prepare_xy returns (X, y) with correct shapes."""
    df = pd.DataFrame({
        "a": [1, 2, 3],
        "b": [10, 20, 30],
        TARGET: [5.0, 15.0, 25.0],
    })
    X, y = _prepare_xy(df, ["a", "b"])
    assert X.shape == (3, 2)
    assert y.shape == (3,)
    assert list(y) == [5.0, 15.0, 25.0]


def test_prepare_xy_numeric_fillna():
    """Numeric NaN are filled with 0."""
    df = pd.DataFrame({
        "a": [1.0, np.nan, 3.0],
        TARGET: [10.0, 20.0, 30.0],
    })
    X, y = _prepare_xy(df, ["a"])
    assert X["a"].iloc[1] == 0.0


def test_prepare_xy_categorical_encoded():
    """Categorical/object columns are label-encoded to float."""
    df = pd.DataFrame({
        "cat": ["x", "y", "x"],
        TARGET: [1.0, 2.0, 3.0],
    })
    X, y = _prepare_xy(df, ["cat"])
    assert pd.api.types.is_numeric_dtype(X["cat"])
    assert X.shape == (3, 1)


# --- _get_feature_cols_no_seller ---


def test_get_feature_cols_no_seller_excludes_seller_columns():
    """Returned list has no column whose name contains 'seller'."""
    df = pd.DataFrame({
        "buyer_prev_assets_120d": [1, 2],
        "seller_prev_assets_120d": [3, 4],
        "face_value": [100, 200],
        "grace_days_bucket": ["1-7d", "8-15d"],
        TARGET: [10.0, 20.0],
        "created_at": pd.to_datetime(["2024-01-01", "2024-01-02"]),
        "settled_at": pd.to_datetime(["2024-01-05", "2024-01-06"]),
    })
    cols = _get_feature_cols_no_seller(df)
    assert "seller_prev_assets_120d" not in cols
    assert "buyer_prev_assets_120d" in cols or "face_value" in cols  # at least one non-excluded


def test_get_feature_cols_no_seller_excludes_metadata_and_target():
    """EXCLUDE set (ids, dates, target, etc.) are not in feature list."""
    df = pd.DataFrame({
        "asset_id": ["id1", "id2"],
        "buyer_tax_id": ["b1", "b2"],
        "created_at": pd.to_datetime(["2024-01-01", "2024-01-02"]),
        "due_date": pd.to_datetime(["2024-02-01", "2024-02-02"]),
        "settled_at": pd.to_datetime(["2024-01-15", "2024-01-16"]),
        "time_to_payment": [14, 15],
        TARGET: [14.0, 15.0],
        "face_value": [100, 200],
        "grace_days_bucket": ["1-7d", "8-15d"],
    })
    cols = _get_feature_cols_no_seller(df)
    assert "asset_id" not in cols
    assert TARGET not in cols
    assert "created_at" not in cols
    assert "face_value" in cols or "grace_days_bucket" in cols


# --- DEFAULT_PARAMS ---


def test_default_params_has_required_lgb_keys():
    """DEFAULT_PARAMS contains keys expected by LGBMRegressor."""
    required = ["n_estimators", "max_depth", "learning_rate", "num_leaves", "random_state"]
    for k in required:
        assert k in DEFAULT_PARAMS


def test_train_mlflow_integration_small_data():
    """Smoke test: _prepare_xy + LGBM fit on small synthetic feature df (no MLflow)."""
    np.random.seed(42)
    n = 50
    df = pd.DataFrame({
        "buyer_prev_assets_120d": np.random.randint(0, 20, n),
        "buyer_avg_time_to_payment_120d": np.random.uniform(10, 60, n),
        "buyer_late_count_120d": np.random.randint(0, 5, n),
        "face_value": np.random.uniform(100, 5000, n),
        "grace_days_bucket": np.random.choice(["1-7d", "8-15d", "16-30d"], n),
        TARGET: np.random.uniform(5, 80, n),
    })
    cols = _get_feature_cols_no_seller(df)
    assert len(cols) >= 1
    X, y = _prepare_xy(df, cols)
    model = lgb.LGBMRegressor(**DEFAULT_PARAMS)
    model.fit(X, y)
    pred = model.predict(X)
    assert pred.shape == (n,)
    mae = np.abs(pred - y).mean()
    assert mae >= 0 and mae < 1000  # sanity
