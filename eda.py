"""
eda.py
======
Exploratory Data Analysis (EDA) module for the AI Data Analyst Assistant.

Responsibilities
----------------
- Compute descriptive statistics, skewness, and kurtosis.
- Generate correlation matrices and heatmaps.
- Produce histograms, box plots, scatter plots, and pair plots.
- Detect and visualise class imbalance for categorical targets.

All plotting functions return a ``matplotlib.figure.Figure`` so callers can
save, display, or embed the figure as they see fit.  No ``plt.show()`` is
called inside this module, keeping it environment-agnostic.
"""

from __future__ import annotations

import logging
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Consistent style defaults
# ---------------------------------------------------------------------------
_STYLE = "seaborn-v0_8-whitegrid"
_PALETTE = "viridis"
_FIG_DPI = 120


def _apply_style() -> None:
    """Apply a consistent matplotlib style."""
    plt.style.use(_STYLE)


# ---------------------------------------------------------------------------
# Descriptive statistics
# ---------------------------------------------------------------------------

def descriptive_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Return extended descriptive statistics for numeric columns.

    In addition to the standard ``describe()`` output this includes:

    - ``skewness`` — asymmetry of the distribution.
    - ``kurtosis``  — tail-heaviness of the distribution.
    - ``missing``   — count of missing values.
    - ``missing%``  — percentage of missing values.

    Parameters
    ----------
    df:
        Input DataFrame.

    Returns
    -------
    pd.DataFrame
        Statistics table with one column per numeric variable.
    """
    num = df.select_dtypes(include="number")
    desc = num.describe().T
    desc["skewness"] = num.skew()
    desc["kurtosis"] = num.kurtosis()
    desc["missing"] = num.isnull().sum()
    desc["missing%"] = (num.isnull().mean() * 100).round(2)
    logger.info("Descriptive stats computed for %d numeric column(s).", len(num.columns))
    return desc.round(4)


def categorical_summary(df: pd.DataFrame, max_categories: int = 20) -> dict:
    """Summarise categorical / object / boolean columns.

    Parameters
    ----------
    df:
        Input DataFrame.
    max_categories:
        Maximum number of distinct values to list per column.

    Returns
    -------
    dict
        ``{column_name: {"dtype": ..., "nunique": ..., "top_values": pd.Series}}``
    """
    cat_cols = df.select_dtypes(include=["object", "category", "bool"]).columns
    summary = {}
    for col in cat_cols:
        vc = df[col].value_counts().head(max_categories)
        summary[col] = {
            "dtype": str(df[col].dtype),
            "nunique": df[col].nunique(),
            "missing": int(df[col].isnull().sum()),
            "top_values": vc,
        }
    return summary


# ---------------------------------------------------------------------------
# Correlation
# ---------------------------------------------------------------------------

def correlation_matrix(df: pd.DataFrame, method: str = "pearson") -> pd.DataFrame:
    """Compute the pairwise correlation matrix for numeric columns.

    Parameters
    ----------
    df:
        Input DataFrame.
    method:
        ``"pearson"`` (default), ``"spearman"``, or ``"kendall"``.

    Returns
    -------
    pd.DataFrame
        Square correlation matrix.
    """
    num = df.select_dtypes(include="number")
    corr = num.corr(method=method)
    logger.info("Computed %s correlation matrix — %d columns.", method, len(num.columns))
    return corr


def plot_correlation_heatmap(
    df: pd.DataFrame,
    method: str = "pearson",
    figsize: tuple = (10, 8),
    annot: bool = True,
) -> Figure:
    """Plot a heatmap of the pairwise correlation matrix.

    Parameters
    ----------
    df:
        Input DataFrame.
    method:
        Correlation method.
    figsize:
        Matplotlib figure size in inches.
    annot:
        Whether to annotate each cell with the numeric value.

    Returns
    -------
    Figure
    """
    _apply_style()
    corr = correlation_matrix(df, method=method)
    mask = np.triu(np.ones_like(corr, dtype=bool))  # hide upper triangle (duplicate)

    fig, ax = plt.subplots(figsize=figsize, dpi=_FIG_DPI)
    sns.heatmap(
        corr,
        mask=mask,
        annot=annot,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        square=True,
        linewidths=0.5,
        ax=ax,
        cbar_kws={"shrink": 0.8},
    )
    ax.set_title(f"{method.capitalize()} Correlation Heatmap", fontsize=14, pad=12)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Distribution plots
# ---------------------------------------------------------------------------

def plot_histograms(
    df: pd.DataFrame,
    columns: Optional[list] = None,
    bins: int = 30,
    figsize_per_plot: tuple = (4, 3),
) -> Figure:
    """Plot histograms with KDE overlay for numeric columns.

    Parameters
    ----------
    df:
        Input DataFrame.
    columns:
        Specific columns to plot.  ``None`` plots all numeric columns.
    bins:
        Number of histogram bins.
    figsize_per_plot:
        (width, height) for each individual subplot.

    Returns
    -------
    Figure
    """
    _apply_style()
    columns = columns or df.select_dtypes(include="number").columns.tolist()
    n = len(columns)
    ncols = min(3, n)
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(figsize_per_plot[0] * ncols, figsize_per_plot[1] * nrows),
        dpi=_FIG_DPI,
    )
    axes = np.array(axes).flatten()

    for i, col in enumerate(columns):
        data = df[col].dropna()
        axes[i].hist(data, bins=bins, color="#4C72B0", edgecolor="white", alpha=0.85, density=True)
        # KDE overlay
        from scipy.stats import gaussian_kde  # lazy import — only if scipy is available
        try:
            kde = gaussian_kde(data)
            x_range = np.linspace(data.min(), data.max(), 200)
            axes[i].plot(x_range, kde(x_range), color="#DD8452", linewidth=2)
        except Exception:
            pass
        axes[i].set_title(col, fontsize=11)
        axes[i].set_xlabel("")
        axes[i].set_ylabel("Density", fontsize=9)

    # Hide unused axes
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Feature Distributions", fontsize=14, y=1.02)
    fig.tight_layout()
    return fig


def plot_boxplots(
    df: pd.DataFrame,
    columns: Optional[list] = None,
    figsize_per_plot: tuple = (3, 4),
) -> Figure:
    """Plot box plots for numeric columns to visualise spread and outliers.

    Parameters
    ----------
    df:
        Input DataFrame.
    columns:
        Specific columns to plot.  ``None`` plots all numeric columns.
    figsize_per_plot:
        (width, height) for each individual subplot.

    Returns
    -------
    Figure
    """
    _apply_style()
    columns = columns or df.select_dtypes(include="number").columns.tolist()
    n = len(columns)
    ncols = min(4, n)
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(figsize_per_plot[0] * ncols, figsize_per_plot[1] * nrows),
        dpi=_FIG_DPI,
    )
    axes = np.array(axes).flatten()

    for i, col in enumerate(columns):
        sns.boxplot(
            y=df[col].dropna(),
            ax=axes[i],
            color="#4C72B0",
            width=0.5,
            flierprops={"marker": "o", "markersize": 3, "alpha": 0.5},
        )
        axes[i].set_title(col, fontsize=11)
        axes[i].set_xlabel("")

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Box Plots (outlier view)", fontsize=14, y=1.02)
    fig.tight_layout()
    return fig


def plot_scatter(
    df: pd.DataFrame,
    x: str,
    y: str,
    hue: Optional[str] = None,
    figsize: tuple = (7, 5),
) -> Figure:
    """Plot a scatter plot for two numeric columns with an optional regression line.

    Parameters
    ----------
    df:
        Input DataFrame.
    x:
        Column name for the horizontal axis.
    y:
        Column name for the vertical axis.
    hue:
        Optional categorical column for colour coding.
    figsize:
        Figure size.

    Returns
    -------
    Figure
    """
    _apply_style()
    fig, ax = plt.subplots(figsize=figsize, dpi=_FIG_DPI)
    if hue:
        sns.scatterplot(data=df, x=x, y=y, hue=hue, ax=ax, alpha=0.7, palette=_PALETTE)
    else:
        sns.regplot(data=df, x=x, y=y, ax=ax, scatter_kws={"alpha": 0.5}, line_kws={"color": "tomato"})
    ax.set_title(f"{y} vs {x}", fontsize=13)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    fig.tight_layout()
    return fig


def plot_pairplot(
    df: pd.DataFrame,
    columns: Optional[list] = None,
    hue: Optional[str] = None,
) -> Figure:
    """Generate a seaborn pairplot for multi-variable visual exploration.

    Warning: can be slow for many columns.  Limit to ≤8 columns.

    Parameters
    ----------
    df:
        Input DataFrame.
    columns:
        Specific numeric columns to include.
    hue:
        Optional categorical column for colour coding.

    Returns
    -------
    Figure
    """
    columns = columns or df.select_dtypes(include="number").columns.tolist()[:6]
    plot_cols = list(columns) + ([hue] if hue and hue not in columns else [])
    g = sns.pairplot(df[plot_cols], hue=hue, diag_kind="kde", plot_kws={"alpha": 0.5})
    g.fig.suptitle("Pair Plot", y=1.02, fontsize=14)
    return g.fig


# ---------------------------------------------------------------------------
# Categorical plots
# ---------------------------------------------------------------------------

def plot_value_counts(
    df: pd.DataFrame,
    column: str,
    top_n: int = 15,
    figsize: tuple = (8, 4),
) -> Figure:
    """Bar chart of value counts for a categorical column.

    Parameters
    ----------
    df:
        Input DataFrame.
    column:
        Column to visualise.
    top_n:
        Maximum number of categories to display.
    figsize:
        Figure size.

    Returns
    -------
    Figure
    """
    _apply_style()
    counts = df[column].value_counts().head(top_n)
    fig, ax = plt.subplots(figsize=figsize, dpi=_FIG_DPI)
    counts.plot(kind="bar", ax=ax, color=sns.color_palette(_PALETTE, len(counts)), edgecolor="white")
    ax.set_title(f"Value counts — {column}", fontsize=13)
    ax.set_xlabel(column)
    ax.set_ylabel("Count")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Full EDA report (returns a dict of figures and stats)
# ---------------------------------------------------------------------------

def run_full_eda(df: pd.DataFrame) -> dict:
    """Run a standard EDA pipeline and return all artefacts.

    Parameters
    ----------
    df:
        Cleaned input DataFrame.

    Returns
    -------
    dict
        Keys:
        - ``"stats"``           → descriptive statistics DataFrame.
        - ``"cat_summary"``     → categorical summary dict.
        - ``"corr_heatmap"``    → Figure.
        - ``"histograms"``      → Figure.
        - ``"boxplots"``        → Figure.
    """
    results = {
        "stats": descriptive_stats(df),
        "cat_summary": categorical_summary(df),
    }

    num_cols = df.select_dtypes(include="number").columns.tolist()
    if len(num_cols) >= 2:
        results["corr_heatmap"] = plot_correlation_heatmap(df)
    if num_cols:
        results["histograms"] = plot_histograms(df, columns=num_cols[:9])
        results["boxplots"] = plot_boxplots(df, columns=num_cols[:9])

    logger.info("Full EDA pipeline complete.")
    return results
