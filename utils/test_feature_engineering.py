"""
Unit tests for behavior feature functions from feature_engineering (buyer_behavior_fast, buyer_seller_behavior_fast).
Run: python -m pytest tests/test_feature_engineering.py -v
  or: python -m unittest tests.test_feature_engineering -v
"""
import unittest
import numpy as np
import pandas as pd

from utils.feature_engineering import buyer_behavior_fast, buyer_seller_behavior_fast


def _make_group(
    created_ts_list,
    settled_at_list=None,
    time_to_payment_list=None,
    late_list=None,
    face_value_list=None,
    index=None,
):
    """Build a minimal group DataFrame with _created_ts, settled_at, time_to_payment_days, optional late_payment, face_value."""
    n = len(created_ts_list)
    if index is None:
        index = pd.RangeIndex(n)
    df = pd.DataFrame(
        {
            "_created_ts": pd.to_datetime(created_ts_list),
            "settled_at": pd.to_datetime(settled_at_list) if settled_at_list else [pd.NaT] * n,
            "time_to_payment_days": time_to_payment_list if time_to_payment_list is not None else [0.0] * n,
        },
        index=index,
    )
    if late_list is not None:
        df["late_payment"] = late_list
    if face_value_list is not None:
        df["face_value"] = face_value_list
    return df


# --- buyer_seller_behavior_fast ---


class TestBuyerSellerBehaviorFast(unittest.TestCase):
    """Tests for buyer_seller_behavior_fast."""

    def test_single_row_prev_zero_avg_nan(self):
        """When there is only one row, prev_assets=0 and avg_time_to_payment is NaN (no previous rows)."""
        g = _make_group(["2024-01-15"], settled_at_list=["2024-02-01"], time_to_payment_list=[17.0])
        out = buyer_seller_behavior_fast(g, 30, "30d")
        self.assertEqual(out["buyer_seller_prev_assets_30d"].iloc[0], 0)
        self.assertTrue(pd.isna(out["buyer_seller_avg_time_to_payment_30d"].iloc[0]))

    def test_no_current_row_in_avg(self):
        """Avg must be based only on previous rows: when prev=1 but previous not settled -> avg NaN (no leakage)."""
        g = _make_group(
            ["2024-01-01", "2024-01-15"],
            settled_at_list=[pd.NaT, "2024-02-01"],
            time_to_payment_list=[0.0, 20.0],
        )
        out = buyer_seller_behavior_fast(g, 60, "60d")
        self.assertEqual(out["buyer_seller_prev_assets_60d"].iloc[0], 0)
        self.assertTrue(pd.isna(out["buyer_seller_avg_time_to_payment_60d"].iloc[0]))
        self.assertEqual(out["buyer_seller_prev_assets_60d"].iloc[1], 1)
        self.assertTrue(pd.isna(out["buyer_seller_avg_time_to_payment_60d"].iloc[1]))

    def test_avg_from_previous_settled_only(self):
        """Avg is average of previous settled assets' time_to_payment."""
        g = _make_group(
            ["2024-01-01", "2024-01-15", "2024-01-20"],
            settled_at_list=["2024-01-20", "2024-01-25", pd.NaT],
            time_to_payment_list=[19.0, 10.0, 0.0],
        )
        out = buyer_seller_behavior_fast(g, 60, "60d")
        self.assertEqual(out["buyer_seller_prev_assets_60d"].iloc[2], 2)
        self.assertAlmostEqual(out["buyer_seller_avg_time_to_payment_60d"].iloc[2], 14.5)

    def test_window_excludes_old(self):
        """Only assets within the window (by created_ts) are counted."""
        g = _make_group(
            ["2024-01-01", "2024-01-15", "2024-02-20"],
            settled_at_list=["2024-01-10", "2024-01-25", pd.NaT],
            time_to_payment_list=[9.0, 10.0, 0.0],
        )
        out30 = buyer_seller_behavior_fast(g, 30, "30d")
        out60 = buyer_seller_behavior_fast(g, 60, "60d")
        self.assertEqual(out30["buyer_seller_prev_assets_30d"].iloc[2], 0)
        self.assertEqual(out60["buyer_seller_prev_assets_60d"].iloc[2], 2)

    def test_index_preserved(self):
        """Output index equals input group index."""
        idx = pd.Index([10, 20, 30])
        g = _make_group(["2024-01-01", "2024-01-02", "2024-01-03"], index=idx)
        out = buyer_seller_behavior_fast(g, 30, "30d")
        self.assertEqual(out.index.tolist(), [10, 20, 30])

    def test_suffix_in_columns(self):
        """Column names use the given suffix."""
        g = _make_group(["2024-01-01"])
        out = buyer_seller_behavior_fast(g, 30, "30d")
        self.assertIn("buyer_seller_prev_assets_30d", out.columns)
        self.assertIn("buyer_seller_avg_time_to_payment_30d", out.columns)

    def test_prev_zero_implies_avg_nan(self):
        """When prev_assets=0, avg must be NaN (no positive avg with zero previous assets)."""
        g = _make_group(
            ["2024-01-01", "2024-01-15", "2024-01-20"],
            settled_at_list=["2024-01-05", "2024-01-25", "2024-02-01"],
            time_to_payment_list=[4.0, 10.0, 12.0],
        )
        out = buyer_seller_behavior_fast(g, 30, "30d")
        for i in range(len(out)):
            if out["buyer_seller_prev_assets_30d"].iloc[i] == 0:
                self.assertTrue(
                    pd.isna(out["buyer_seller_avg_time_to_payment_30d"].iloc[i]),
                    f"Row {i}: prev_assets=0 but avg is not NaN",
                )

    def test_prev_monotonic_in_time(self):
        """Within a group sorted by _created_ts, prev_assets is non-decreasing."""
        g = _make_group(
            ["2024-01-01", "2024-01-10", "2024-01-20", "2024-01-30"],
            settled_at_list=["2024-01-05", pd.NaT, "2024-01-25", "2024-02-05"],
            time_to_payment_list=[4.0, 0.0, 5.0, 6.0],
        )
        out = buyer_seller_behavior_fast(g, 60, "60d")
        prev = out["buyer_seller_prev_assets_60d"].values
        for i in range(len(prev) - 1):
            self.assertLessEqual(prev[i], prev[i + 1])

    def test_avg_face_value_previous_only(self):
        """avg_face_value is average face_value of previous assets in window; NaN when prev=0."""
        g = _make_group(
            ["2024-01-01", "2024-01-10", "2024-01-20"],
            face_value_list=[100.0, 200.0, 300.0],
        )
        out = buyer_seller_behavior_fast(g, 60, "60d")
        self.assertTrue(pd.isna(out["buyer_seller_avg_face_value_60d"].iloc[0]))
        self.assertEqual(out["buyer_seller_avg_face_value_60d"].iloc[1], 100.0)
        self.assertAlmostEqual(out["buyer_seller_avg_face_value_60d"].iloc[2], 150.0)  # (100+200)/2


# --- buyer_behavior_fast ---


class TestBuyerBehaviorFast(unittest.TestCase):
    """Tests for buyer_behavior_fast."""

    def test_single_row_prev_zero_avg_nan(self):
        """Single row: prev=0, avg=NaN, paid=0, late=0."""
        g = _make_group(["2024-01-15"], settled_at_list=["2024-02-01"], time_to_payment_list=[17.0])
        out = buyer_behavior_fast(g, 30, "30d")
        self.assertEqual(out["buyer_prev_assets_30d"].iloc[0], 0)
        self.assertTrue(pd.isna(out["buyer_avg_time_to_payment_30d"].iloc[0]))
        self.assertEqual(out["buyer_paid_count_30d"].iloc[0], 0)
        self.assertEqual(out["buyer_late_count_30d"].iloc[0], 0)

    def test_paid_count_previous_only(self):
        """paid_count counts only previous settled rows."""
        g = _make_group(
            ["2024-01-01", "2024-01-15"],
            settled_at_list=["2024-01-10", "2024-01-25"],
            time_to_payment_list=[9.0, 10.0],
        )
        out = buyer_behavior_fast(g, 60, "60d")
        self.assertEqual(out["buyer_paid_count_60d"].iloc[0], 0)
        self.assertEqual(out["buyer_paid_count_60d"].iloc[1], 1)
        self.assertAlmostEqual(out["buyer_avg_time_to_payment_60d"].iloc[1], 9.0)

    def test_late_count_when_column_present(self):
        """late_count counts previous late payments when late_payment column exists."""
        g = _make_group(
            ["2024-01-01", "2024-01-15"],
            settled_at_list=["2024-01-10", "2024-01-25"],
            time_to_payment_list=[9.0, 10.0],
            late_list=[True, False],
        )
        out = buyer_behavior_fast(g, 60, "60d")
        self.assertEqual(out["buyer_late_count_60d"].iloc[0], 0)
        self.assertEqual(out["buyer_late_count_60d"].iloc[1], 1)

    def test_no_late_column_zero_late_count(self):
        """When late_payment column is missing, late_count is 0."""
        g = _make_group(
            ["2024-01-01", "2024-01-15"],
            settled_at_list=["2024-01-10", "2024-01-25"],
            time_to_payment_list=[9.0, 10.0],
        )
        out = buyer_behavior_fast(g, 60, "60d")
        self.assertTrue((out["buyer_late_count_60d"] == 0).all())

    def test_buyer_avg_face_value_previous_only(self):
        """buyer_avg_face_value is average face_value of previous assets in window; NaN when prev=0."""
        g = _make_group(
            ["2024-01-01", "2024-01-10", "2024-01-20"],
            face_value_list=[50.0, 150.0, 250.0],
        )
        out = buyer_behavior_fast(g, 60, "60d")
        self.assertTrue(pd.isna(out["buyer_avg_face_value_60d"].iloc[0]))
        self.assertEqual(out["buyer_avg_face_value_60d"].iloc[1], 50.0)
        self.assertAlmostEqual(out["buyer_avg_face_value_60d"].iloc[2], 100.0)  # (50+150)/2


# --- integration: buyer_seller <= buyer always ---


class TestBuyerSellerLeqBuyerInvariant(unittest.TestCase):
    """After running the full pipeline (groupby buyer, groupby buyer_seller, merge), buyer_seller_prev_* <= buyer_prev_* for every row."""

    def test_buyer_seller_leq_buyer_always_30d_60d_120d(self):
        """For every row and window: buyer_seller_prev_assets <= buyer_prev_assets. Uses reindex+join like notebook."""
        df = pd.DataFrame(
            {
                "buyer_tax_id": ["B1", "B1", "B1", "B2"],
                "seller_tax_id": ["S1", "S1", "S2", "S1"],
                "_created_ts": pd.to_datetime(["2024-01-01", "2024-01-10", "2024-01-20", "2024-01-05"]),
                "settled_at": pd.to_datetime(["2024-01-15", "2024-01-25", pd.NaT, "2024-01-20"]),
                "time_to_payment_days": [14.0, 15.0, 0.0, 15.0],
                "face_value": [100.0, 200.0, 300.0, 150.0],
            }
        )
        df = df.reset_index(drop=True)
        for window_days, suffix in [(30, "30d"), (60, "60d"), (120, "120d")]:
            buyer_feat = df.groupby("buyer_tax_id", sort=False).apply(
                lambda g: buyer_behavior_fast(g, window_days, suffix)
            )
            if isinstance(buyer_feat.index, pd.MultiIndex):
                buyer_feat = buyer_feat.droplevel(0)
            buyer_feat = buyer_feat.reindex(df.index)
            merged = df.join(buyer_feat)
            bs_feat = df.groupby(["buyer_tax_id", "seller_tax_id"], sort=False).apply(
                lambda g: buyer_seller_behavior_fast(g, window_days, suffix)
            )
            if isinstance(bs_feat.index, pd.MultiIndex):
                bs_feat = bs_feat.droplevel([0, 1])
            bs_feat = bs_feat.reindex(df.index)
            merged = merged.join(bs_feat)
            b_col = f"buyer_prev_assets_{suffix}"
            bs_col = f"buyer_seller_prev_assets_{suffix}"
            self.assertIn(b_col, merged.columns, f"Missing {b_col}")
            self.assertIn(bs_col, merged.columns, f"Missing {bs_col}")
            leq = (merged[bs_col] <= merged[b_col]).all()
            self.assertTrue(leq, f"{suffix}: buyer_seller_prev_assets should be <= buyer_prev_assets for every row")



if __name__ == "__main__":
    unittest.main()
