"""
data_loader.py
==============
Handles all data ingestion and preprocessing for the AI Data Analyst Assistant.

Responsibilities
----------------
- Load data from CSV, Excel, JSON, and SQL databases.
- Perform cleaning: missing values, type coercion, outlier detection, deduplication.
- Validate data integrity and produce a structured DataProfile report.

Design notes
------------
Every public function returns a plain pandas DataFrame so downstream modules
stay decoupled from the loader internals.  Errors raise descriptive exceptions
rather than returning None so callers can handle failures explicitly.
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd
from scipy import stats  # for Z-score outlier detection

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Loading helpers
# ---------------------------------------------------------------------------

def load_csv(path: Union[str, Path], **kwargs) -> pd.DataFrame:
    """Load a CSV file into a DataFrame.

    Parameters
    ----------
    path:
        Absolute or relative path to the CSV file.
    **kwargs:
        Extra keyword arguments forwarded to ``pd.read_csv``.

    Returns
    -------
    pd.DataFrame

    Raises
    ------
    FileNotFoundError
        If *path* does not exist.
    ValueError
        If the file is empty or unparseable.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")
    df = pd.read_csv(path, **kwargs)
    if df.empty:
        raise ValueError(f"CSV file is empty: {path}")
    logger.info("Loaded CSV '%s' — %d rows × %d cols", path.name, *df.shape)
    return df


def load_excel(path: Union[str, Path], sheet_name: Union[str, int] = 0, **kwargs) -> pd.DataFrame:
    """Load an Excel workbook sheet into a DataFrame.

    Parameters
    ----------
    path:
        Path to the .xlsx / .xls file.
    sheet_name:
        Sheet name (str) or 0-indexed position (int).  Defaults to the first sheet.
    **kwargs:
        Extra keyword arguments forwarded to ``pd.read_excel``.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Excel file not found: {path}")
    df = pd.read_excel(path, sheet_name=sheet_name, **kwargs)
    if df.empty:
        raise ValueError(f"Excel sheet is empty: {path} [{sheet_name}]")
    logger.info("Loaded Excel '%s' sheet '%s' — %d rows × %d cols", path.name, sheet_name, *df.shape)
    return df


def load_json(path: Union[str, Path], **kwargs) -> pd.DataFrame:
    """Load a JSON file into a DataFrame.

    Supports both JSON records (list of dicts) and column-oriented formats.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"JSON file not found: {path}")
    df = pd.read_json(path, **kwargs)
    if df.empty:
        raise ValueError(f"JSON file produced an empty DataFrame: {path}")
    logger.info("Loaded JSON '%s' — %d rows × %d cols", path.name, *df.shape)
    return df


def load_sql(query: str, connection) -> pd.DataFrame:
    """Execute a SQL query and return the result as a DataFrame.

    Parameters
    ----------
    query:
        A valid SQL SELECT statement.
    connection:
        Any object accepted by ``pd.read_sql`` — e.g. a SQLAlchemy engine or
        a raw ``sqlite3`` / ``psycopg2`` connection.
    """
    df = pd.read_sql(query, connection)
    logger.info("SQL query returned %d rows × %d cols", *df.shape)
    return df


def load_file(path: Union[str, Path], **kwargs) -> pd.DataFrame:
    """Auto-detect file format from the extension and dispatch to the correct loader.

    Supported extensions: ``.csv``, ``.xlsx``, ``.xls``, ``.json``.

    Parameters
    ----------
    path:
        Path to the data file.
    **kwargs:
        Forwarded to the underlying loader.

    Raises
    ------
    ValueError
        If the extension is unsupported.
    """
    ext = Path(path).suffix.lower()
    loaders = {
        ".csv": load_csv,
        ".xlsx": load_excel,
        ".xls": load_excel,
        ".json": load_json,
    }
    if ext not in loaders:
        raise ValueError(
            f"Unsupported file extension '{ext}'. Supported: {', '.join(loaders)}"
        )
    return loaders[ext](path, **kwargs)


# ---------------------------------------------------------------------------
# Cleaning helpers
# ---------------------------------------------------------------------------

def handle_missing_values(
    df: pd.DataFrame,
    strategy: str = "mean",
    fill_value=None,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Impute or drop columns / rows with missing values.

    Parameters
    ----------
    df:
        Input DataFrame.
    strategy:
        One of ``"mean"``, ``"median"``, ``"mode"``, ``"constant"``, or ``"drop"``.
        - ``"mean"`` / ``"median"`` — fills numeric columns only; leaves object columns untouched.
        - ``"mode"`` — uses the most frequent value for each column.
        - ``"constant"`` — fills with *fill_value*.
        - ``"drop"`` — drops rows that contain *any* missing value.
    fill_value:
        Used when ``strategy="constant"``.
    threshold:
        Columns whose missing-value ratio exceeds this proportion are always
        dropped before imputation (default 50 %).

    Returns
    -------
    pd.DataFrame
        A **copy** of the input with missing values handled.
    """
    df = df.copy()

    # Drop columns that are almost entirely missing.
    missing_ratio = df.isnull().mean()
    high_missing = missing_ratio[missing_ratio > threshold].index.tolist()
    if high_missing:
        logger.warning(
            "Dropping %d column(s) with >%.0f%% missing values: %s",
            len(high_missing), threshold * 100, high_missing,
        )
        df.drop(columns=high_missing, inplace=True)

    if strategy == "drop":
        before = len(df)
        df.dropna(inplace=True)
        logger.info("Dropped %d rows with missing values.", before - len(df))
    elif strategy == "mean":
        df.fillna(df.select_dtypes(include="number").mean(), inplace=True)
    elif strategy == "median":
        df.fillna(df.select_dtypes(include="number").median(), inplace=True)
    elif strategy == "mode":
        df.fillna(df.mode().iloc[0], inplace=True)
    elif strategy == "constant":
        df.fillna(fill_value, inplace=True)
    else:
        raise ValueError(f"Unknown missing-value strategy: '{strategy}'")

    return df


def convert_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Attempt automatic dtype inference and conversion.

    - Numeric strings → ``float64``.
    - Date-like strings → ``datetime64``.
    - Low-cardinality object columns → ``category``.

    Parameters
    ----------
    df:
        Input DataFrame.

    Returns
    -------
    pd.DataFrame
        A copy with improved dtypes.
    """
    df = df.copy()
    for col in df.select_dtypes(include="object").columns:
        # Try numeric first.
        converted = pd.to_numeric(df[col], errors="coerce")
        if converted.notna().sum() / len(df) > 0.8:
            df[col] = converted
            continue
        # Try datetime.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            converted_dt = pd.to_datetime(df[col], errors="coerce", infer_datetime_format=True)
        if converted_dt.notna().sum() / len(df) > 0.8:
            df[col] = converted_dt
            continue
        # Downcast to category if low-cardinality.
        if df[col].nunique() / len(df) < 0.05:
            df[col] = df[col].astype("category")

    logger.info("Dtype conversion complete.")
    return df


def remove_duplicates(df: pd.DataFrame, subset: Optional[list] = None) -> pd.DataFrame:
    """Remove duplicate rows.

    Parameters
    ----------
    df:
        Input DataFrame.
    subset:
        Columns to consider for identifying duplicates.  ``None`` uses all columns.

    Returns
    -------
    pd.DataFrame
    """
    before = len(df)
    df = df.drop_duplicates(subset=subset).reset_index(drop=True)
    dropped = before - len(df)
    if dropped:
        logger.info("Removed %d duplicate row(s).", dropped)
    return df


def detect_and_handle_outliers(
    df: pd.DataFrame,
    method: str = "iqr",
    action: str = "clip",
    z_threshold: float = 3.0,
) -> pd.DataFrame:
    """Detect outliers in numeric columns and clip or remove them.

    Parameters
    ----------
    df:
        Input DataFrame.
    method:
        ``"iqr"`` (interquartile range) or ``"zscore"``.
    action:
        ``"clip"`` — replaces outliers with the fence values (non-destructive).
        ``"drop"`` — removes rows containing outliers.
    z_threshold:
        Z-score cutoff when ``method="zscore"``.

    Returns
    -------
    pd.DataFrame
    """
    df = df.copy()
    num_cols = df.select_dtypes(include="number").columns.tolist()

    if method == "iqr":
        Q1 = df[num_cols].quantile(0.25)
        Q3 = df[num_cols].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        if action == "clip":
            df[num_cols] = df[num_cols].clip(lower=lower, upper=upper, axis=1)
        else:
            mask = ((df[num_cols] < lower) | (df[num_cols] > upper)).any(axis=1)
            df = df[~mask].reset_index(drop=True)
    elif method == "zscore":
        z = np.abs(stats.zscore(df[num_cols].dropna()))
        if action == "clip":
            # Clip to ±z_threshold standard deviations from the mean.
            means = df[num_cols].mean()
            stds = df[num_cols].std()
            df[num_cols] = df[num_cols].clip(
                lower=means - z_threshold * stds,
                upper=means + z_threshold * stds,
                axis=1,
            )
        else:
            mask = (z > z_threshold).any(axis=1)
            df = df[~mask].reset_index(drop=True)
    else:
        raise ValueError(f"Unknown outlier method: '{method}'")

    logger.info("Outlier handling complete — method=%s, action=%s.", method, action)
    return df


# ---------------------------------------------------------------------------
# Data profiling
# ---------------------------------------------------------------------------

def profile_dataframe(df: pd.DataFrame) -> dict:
    """Generate a compact data-quality profile.

    Returns
    -------
    dict
        Keys: ``shape``, ``dtypes``, ``missing``, ``duplicates``, ``numeric_summary``.
    """
    missing = df.isnull().sum()
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing": missing[missing > 0].to_dict(),
        "missing_pct": (df.isnull().mean() * 100).round(2).to_dict(),
        "duplicates": int(df.duplicated().sum()),
        "numeric_summary": df.describe().round(4).to_dict(),
        "cardinality": df.nunique().to_dict(),
    }


# ---------------------------------------------------------------------------
# Full preprocessing pipeline
# ---------------------------------------------------------------------------

def preprocess(
    df: pd.DataFrame,
    missing_strategy: str = "mean",
    outlier_method: str = "iqr",
    outlier_action: str = "clip",
) -> pd.DataFrame:
    """Run the full cleaning pipeline in the recommended order.

    Steps:
    1. Remove duplicates.
    2. Convert dtypes.
    3. Handle missing values.
    4. Detect and handle outliers.

    Parameters
    ----------
    df:
        Raw input DataFrame.
    missing_strategy:
        Passed to :func:`handle_missing_values`.
    outlier_method:
        Passed to :func:`detect_and_handle_outliers`.
    outlier_action:
        Passed to :func:`detect_and_handle_outliers`.

    Returns
    -------
    pd.DataFrame
        Cleaned, type-converted DataFrame ready for analysis.
    """
    df = remove_duplicates(df)
    df = convert_dtypes(df)
    df = handle_missing_values(df, strategy=missing_strategy)
    df = detect_and_handle_outliers(df, method=outlier_method, action=outlier_action)
    logger.info("Preprocessing pipeline complete — final shape: %s", df.shape)
    return df
