"""Unit tests for src.predict."""
import numpy as np
import pandas as pd
import pytest
import lightgbm as lgb

from src.predict import predict_time_to_payment


def test_predict_time_to_payment_returns_non_negative():
    """predict_time_to_payment clips predictions to non-negative."""
    # Minimal feature list matching what prepare_x expects (numeric + optional cat)
    feature_list = ["grace_days_bucket", "buyer_prev_assets_120d", "buyer_avg_time_to_payment_120d"]
    df = pd.DataFrame({
        "grace_days_bucket": ["1-7d", "16-30d", "-1y-0d"],
        "buyer_prev_assets_120d": [0, 5, 10],
        "buyer_avg_time_to_payment_120d": [20.0, 35.0, np.nan],
    })
    # Model that could predict negative (e.g. intercept -10)
    X = df.copy()
    X["grace_days_bucket"] = pd.Categorical(X["grace_days_bucket"]).codes
    X = X.astype(np.float32).fillna(0)
    model = lgb.LGBMRegressor(n_estimators=2, max_depth=2, random_state=42, verbosity=-1)
    model.fit(X, np.array([10.0, 20.0, 30.0]))
    pred = predict_time_to_payment(df, model, feature_list)
    assert pred.shape == (3,)
    assert (pred >= 0).all()
    assert np.issubdtype(pred.dtype, np.floating)


def test_predict_time_to_payment_shape_matches_rows():
    """Output length equals number of rows in df."""
    feature_list = ["a", "b"]
    df = pd.DataFrame({"a": [1, 2, 3, 4], "b": [10, 20, 30, 40]})
    model = lgb.LGBMRegressor(n_estimators=2, max_depth=2, random_state=42, verbosity=-1)
    model.fit(df[feature_list], np.array([5.0, 15.0, 25.0, 35.0]))
    pred = predict_time_to_payment(df, model, feature_list)
    assert len(pred) == 4


def test_predict_time_to_payment_handles_nan_in_features():
    """prepare_x fills NaN so model can predict."""
    feature_list = ["x"]
    df = pd.DataFrame({"x": [1.0, np.nan, 3.0]})
    model = lgb.LGBMRegressor(n_estimators=2, max_depth=2, random_state=42, verbosity=-1)
    model.fit(np.array([[1], [2], [3]], dtype=np.float32), np.array([10.0, 20.0, 30.0]))
    pred = predict_time_to_payment(df, model, feature_list)
    assert len(pred) == 3
    assert (pred >= 0).all()
