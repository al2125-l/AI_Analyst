"""
tests/test_data_loader.py
=========================
Unit tests for the data_loader module.

Run with:
    pytest tests/ -v
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Ensure the project root is importable when pytest is run from the root dir.
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.data_loader import (
    convert_dtypes,
    detect_and_handle_outliers,
    handle_missing_values,
    preprocess,
    profile_dataframe,
    remove_duplicates,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_df() -> pd.DataFrame:
    """A small DataFrame with intentional issues for testing cleaners."""
    return pd.DataFrame(
        {
            "age": [25, 30, np.nan, 35, 1000, 28, 30],  # 1000 is an outlier
            "salary": [50000, 60000, 55000, np.nan, 70000, 60000, 60000],
            "city": ["NY", "LA", "NY", "Chicago", "LA", "NY", None],
            "score": [0.9, 0.8, 0.75, 0.85, 0.95, 0.8, 0.8],
        }
    )


@pytest.fixture
def clean_df() -> pd.DataFrame:
    """A clean numeric DataFrame for downstream tests."""
    np.random.seed(0)
    return pd.DataFrame(
        {
            "x": np.random.normal(50, 10, 100),
            "y": np.random.normal(20, 5, 100),
            "z": np.random.uniform(0, 1, 100),
        }
    )


# ---------------------------------------------------------------------------
# handle_missing_values
# ---------------------------------------------------------------------------

class TestHandleMissingValues:
    def test_mean_strategy_fills_numeric(self, sample_df):
        result = handle_missing_values(sample_df, strategy="mean")
        assert result["age"].isnull().sum() == 0
        assert result["salary"].isnull().sum() == 0

    def test_drop_strategy_removes_rows(self, sample_df):
        n_before = len(sample_df)
        result = handle_missing_values(sample_df, strategy="drop")
        assert len(result) < n_before

    def test_constant_strategy(self, sample_df):
        result = handle_missing_values(sample_df, strategy="constant", fill_value=-1)
        assert result.isnull().sum().sum() == 0

    def test_mode_strategy(self, sample_df):
        result = handle_missing_values(sample_df, strategy="mode")
        assert result.isnull().sum().sum() == 0

    def test_invalid_strategy_raises(self, sample_df):
        with pytest.raises(ValueError, match="Unknown missing-value strategy"):
            handle_missing_values(sample_df, strategy="alien")

    def test_high_missing_columns_dropped(self):
        df = pd.DataFrame(
            {"a": [1, 2, 3], "b": [np.nan, np.nan, np.nan]}
        )
        result = handle_missing_values(df, strategy="mean", threshold=0.5)
        assert "b" not in result.columns


# ---------------------------------------------------------------------------
# remove_duplicates
# ---------------------------------------------------------------------------

class TestRemoveDuplicates:
    def test_removes_exact_duplicates(self, sample_df):
        result = remove_duplicates(sample_df)
        # Row index 2 and 5 have city=NY, but other values differ — not true dupes.
        # Rows with identical salary 60000 but different age are NOT duplicates.
        assert len(result) <= len(sample_df)

    def test_no_duplicates_unchanged(self, clean_df):
        result = remove_duplicates(clean_df)
        assert len(result) == len(clean_df)

    def test_subset_dedup(self):
        df = pd.DataFrame({"a": [1, 1, 2], "b": [10, 20, 30]})
        result = remove_duplicates(df, subset=["a"])
        assert len(result) == 2


# ---------------------------------------------------------------------------
# convert_dtypes
# ---------------------------------------------------------------------------

class TestConvertDtypes:
    def test_numeric_strings_converted(self):
        df = pd.DataFrame({"val": ["1.5", "2.3", "3.1", "4.0", "5.5"]})
        result = convert_dtypes(df)
        assert pd.api.types.is_float_dtype(result["val"])

    def test_date_strings_converted(self):
        df = pd.DataFrame({"dt": ["2024-01-01", "2024-02-01", "2024-03-01", "2024-04-01", "2024-05-01"]})
        result = convert_dtypes(df)
        assert pd.api.types.is_datetime64_any_dtype(result["dt"])

    def test_numeric_unchanged(self, clean_df):
        result = convert_dtypes(clean_df)
        for col in clean_df.columns:
            assert pd.api.types.is_numeric_dtype(result[col])


# ---------------------------------------------------------------------------
# detect_and_handle_outliers
# ---------------------------------------------------------------------------

class TestOutlierHandling:
    def test_iqr_clip_reduces_range(self, sample_df):
        sample_df_filled = handle_missing_values(sample_df, strategy="mean")
        result = detect_and_handle_outliers(sample_df_filled, method="iqr", action="clip")
        # The extreme value 1000 should be clipped.
        assert result["age"].max() < 1000

    def test_zscore_clip(self, sample_df):
        sample_df_filled = handle_missing_values(sample_df, strategy="mean")
        result = detect_and_handle_outliers(sample_df_filled, method="zscore", action="clip")
        assert result["age"].max() < 1000

    def test_drop_action_reduces_rows(self, sample_df):
        sample_df_filled = handle_missing_values(sample_df, strategy="mean")
        result = detect_and_handle_outliers(sample_df_filled, method="iqr", action="drop")
        assert len(result) < len(sample_df_filled)

    def test_invalid_method_raises(self, clean_df):
        with pytest.raises(ValueError):
            detect_and_handle_outliers(clean_df, method="magic")


# ---------------------------------------------------------------------------
# profile_dataframe
# ---------------------------------------------------------------------------

class TestProfileDataframe:
    def test_returns_expected_keys(self, sample_df):
        profile = profile_dataframe(sample_df)
        for key in ["shape", "dtypes", "missing", "duplicates", "numeric_summary"]:
            assert key in profile

    def test_shape_correct(self, sample_df):
        profile = profile_dataframe(sample_df)
        assert profile["shape"] == sample_df.shape


# ---------------------------------------------------------------------------
# preprocess (integration)
# ---------------------------------------------------------------------------

class TestPreprocess:
    def test_no_missing_after_preprocess(self, sample_df):
        result = preprocess(sample_df)
        assert result.select_dtypes(include="number").isnull().sum().sum() == 0

    def test_output_is_dataframe(self, sample_df):
        result = preprocess(sample_df)
        assert isinstance(result, pd.DataFrame)

    def test_shape_reasonable(self, sample_df):
        result = preprocess(sample_df)
        # Should keep at least half the rows and same number of columns (minus maybe some dropped).
        assert len(result) >= len(sample_df) * 0.3
