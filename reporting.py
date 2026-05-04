"""
reporting.py
============
Report and visualisation generation for the AI Data Analyst Assistant.

Responsibilities
----------------
- Save matplotlib / Plotly figures to disk.
- Build interactive Plotly charts (histogram, scatter, heatmap, bar).
- Generate a Markdown summary report from EDA and AI analysis results.
- Export the report as a standalone HTML file.

Plotly is optional — if not installed the module falls back gracefully to
static matplotlib output with a logged warning.
"""

from __future__ import annotations

import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

logger = logging.getLogger(__name__)

try:
    import plotly.express as px
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False
    logger.warning(
        "Plotly not installed — interactive charts will not be available. "
        "Run: pip install plotly"
    )


# ---------------------------------------------------------------------------
# Figure saving
# ---------------------------------------------------------------------------

def save_figure(fig: Figure, path: Union[str, Path], dpi: int = 150) -> Path:
    """Save a matplotlib Figure to disk.

    Parameters
    ----------
    fig:
        The Figure to save.
    path:
        Destination file path (.png, .jpg, .svg, .pdf).
    dpi:
        Resolution for raster formats.

    Returns
    -------
    Path
        The resolved output path.
    """
    from typing import Union  # local import for type hint
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved figure to %s", path)
    return path


def save_figures(figures: dict, output_dir: Union[str, Path]) -> dict:
    """Save multiple named matplotlib figures to a directory.

    Parameters
    ----------
    figures:
        ``{name: Figure}`` mapping.
    output_dir:
        Directory to write images into.

    Returns
    -------
    dict
        ``{name: Path}`` mapping of saved paths.
    """
    from typing import Union
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved = {}
    for name, fig in figures.items():
        if isinstance(fig, Figure):
            dest = output_dir / f"{name}.png"
            save_figure(fig, dest)
            saved[name] = dest
    return saved


# ---------------------------------------------------------------------------
# Interactive Plotly charts
# ---------------------------------------------------------------------------

def plotly_histogram(df: pd.DataFrame, column: str, nbins: int = 30):
    """Interactive Plotly histogram for a single column.

    Parameters
    ----------
    df:
        Input DataFrame.
    column:
        Numeric column to plot.
    nbins:
        Number of bins.

    Returns
    -------
    plotly.graph_objects.Figure or None
    """
    if not PLOTLY_AVAILABLE:
        logger.warning("Plotly not available — skipping interactive histogram.")
        return None
    fig = px.histogram(
        df, x=column, nbins=nbins,
        title=f"Distribution of {column}",
        labels={column: column},
        color_discrete_sequence=["#4C72B0"],
    )
    fig.update_layout(bargap=0.05)
    return fig


def plotly_scatter(
    df: pd.DataFrame,
    x: str,
    y: str,
    color: Optional[str] = None,
    trendline: bool = True,
):
    """Interactive Plotly scatter plot with optional OLS trendline.

    Parameters
    ----------
    df:
        Input DataFrame.
    x:
        Horizontal axis column.
    y:
        Vertical axis column.
    color:
        Optional column for colour coding.
    trendline:
        Add a linear trendline.

    Returns
    -------
    plotly.graph_objects.Figure or None
    """
    if not PLOTLY_AVAILABLE:
        return None
    fig = px.scatter(
        df, x=x, y=y, color=color,
        trendline="ols" if trendline else None,
        title=f"{y} vs {x}",
        opacity=0.6,
    )
    return fig


def plotly_correlation_heatmap(df: pd.DataFrame, method: str = "pearson"):
    """Interactive Plotly correlation heatmap.

    Parameters
    ----------
    df:
        Input DataFrame.
    method:
        Correlation method.

    Returns
    -------
    plotly.graph_objects.Figure or None
    """
    if not PLOTLY_AVAILABLE:
        return None
    corr = df.select_dtypes(include="number").corr(method=method)
    fig = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1, zmax=1,
        title=f"{method.capitalize()} Correlation Heatmap",
    )
    fig.update_layout(height=600)
    return fig


def plotly_bar(df: pd.DataFrame, x: str, y: str, color: Optional[str] = None):
    """Interactive Plotly bar chart.

    Parameters
    ----------
    df:
        Input DataFrame (already aggregated or sorted as desired).
    x:
        Category axis column.
    y:
        Value axis column.
    color:
        Optional column for colour coding.

    Returns
    -------
    plotly.graph_objects.Figure or None
    """
    if not PLOTLY_AVAILABLE:
        return None
    fig = px.bar(df, x=x, y=y, color=color, title=f"{y} by {x}")
    return fig


def plotly_box(df: pd.DataFrame, columns: Optional[list] = None):
    """Interactive Plotly box plot for multiple numeric columns.

    Parameters
    ----------
    df:
        Input DataFrame.
    columns:
        Numeric columns to include.  Defaults to all numeric columns.

    Returns
    -------
    plotly.graph_objects.Figure or None
    """
    if not PLOTLY_AVAILABLE:
        return None
    columns = columns or df.select_dtypes(include="number").columns.tolist()[:10]
    melted = df[columns].melt(var_name="Feature", value_name="Value")
    fig = px.box(melted, x="Feature", y="Value", title="Box Plot Overview", points="outliers")
    return fig


# ---------------------------------------------------------------------------
# Markdown report generation
# ---------------------------------------------------------------------------

def _fig_to_md_link(name: str, path: Path) -> str:
    """Return a Markdown image embed for a saved figure."""
    return f"![{name}]({path})\n"


def generate_markdown_report(
    df: pd.DataFrame,
    eda_results: Optional[dict] = None,
    ai_results: Optional[dict] = None,
    figure_paths: Optional[dict] = None,
    dataset_name: str = "Dataset",
) -> str:
    """Build a Markdown report string from analysis results.

    Parameters
    ----------
    df:
        The analysed DataFrame (used for basic metadata).
    eda_results:
        Dict returned by :func:`~src.eda.run_full_eda`.
    ai_results:
        Dict of AI results, e.g. from regression or clustering.
    figure_paths:
        ``{name: Path}`` mapping of saved chart images.
    dataset_name:
        Human-readable name of the dataset.

    Returns
    -------
    str
        Full Markdown report as a string.
    """
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [
        f"# Data Analysis Report — {dataset_name}",
        f"*Generated: {now}*\n",
        "---\n",
        "## 1. Dataset Overview\n",
        f"- **Rows:** {df.shape[0]:,}",
        f"- **Columns:** {df.shape[1]}",
        f"- **Memory usage:** {df.memory_usage(deep=True).sum() / 1024:.1f} KB",
        f"- **Numeric columns:** {len(df.select_dtypes(include='number').columns)}",
        f"- **Categorical columns:** {len(df.select_dtypes(include=['object','category']).columns)}\n",
    ]

    # Missing values
    missing = df.isnull().sum()
    if missing.sum() > 0:
        lines.append("### Missing Values\n")
        lines.append("| Column | Missing | % |\n|--------|---------|---|")
        for col, cnt in missing[missing > 0].items():
            pct = 100 * cnt / len(df)
            lines.append(f"| {col} | {cnt} | {pct:.1f}% |")
        lines.append("")

    # Descriptive statistics
    if eda_results and "stats" in eda_results:
        lines.append("\n## 2. Descriptive Statistics\n")
        lines.append(eda_results["stats"].to_markdown())
        lines.append("")

    # Figures
    if figure_paths:
        lines.append("\n## 3. Visualisations\n")
        for name, path in figure_paths.items():
            lines.append(f"### {name.replace('_', ' ').title()}\n")
            lines.append(_fig_to_md_link(name, path))

    # AI results
    if ai_results:
        lines.append("\n## 4. AI Analysis Results\n")
        for key, val in ai_results.items():
            if key == "metrics" and isinstance(val, dict):
                lines.append("### Model Metrics\n")
                for metric, score in val.items():
                    lines.append(f"- **{metric.upper()}:** {score:.4f}")
            elif key == "cluster_centers" and isinstance(val, pd.DataFrame):
                lines.append("### Cluster Centres\n")
                lines.append(val.round(3).to_markdown())
            lines.append("")

    lines.append("\n---\n*Report generated by AI Data Analyst Assistant*")
    return "\n".join(lines)


def save_markdown_report(report_text: str, path: Union[str, Path]) -> Path:
    """Write a Markdown report string to a .md file.

    Parameters
    ----------
    report_text:
        The Markdown content.
    path:
        Destination file path.

    Returns
    -------
    Path
    """
    from typing import Union
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report_text, encoding="utf-8")
    logger.info("Markdown report saved to %s", path)
    return path


def export_html_report(
    report_text: str,
    output_path: Union[str, Path],
    title: str = "Data Analysis Report",
) -> Path:
    """Convert a Markdown report to a self-contained HTML file.

    Requires the ``markdown`` package (``pip install markdown``).

    Parameters
    ----------
    report_text:
        Markdown content.
    output_path:
        Destination HTML file path.
    title:
        HTML page title.

    Returns
    -------
    Path
    """
    from typing import Union
    try:
        import markdown
        body = markdown.markdown(report_text, extensions=["tables", "fenced_code"])
    except ImportError:
        logger.warning("'markdown' package not installed — writing raw Markdown in <pre>.")
        body = f"<pre>{report_text}</pre>"

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>{title}</title>
  <style>
    body {{ font-family: system-ui, sans-serif; max-width: 900px; margin: 2rem auto; padding: 0 1rem; color: #333; }}
    h1 {{ color: #2c3e50; }} h2 {{ color: #34495e; border-bottom: 1px solid #eee; padding-bottom: .3em; }}
    table {{ border-collapse: collapse; width: 100%; font-size: .85em; }}
    th, td {{ border: 1px solid #ddd; padding: 6px 10px; text-align: left; }}
    th {{ background: #f6f8fa; font-weight: 600; }}
    tr:nth-child(even) {{ background: #fafafa; }}
    img {{ max-width: 100%; border-radius: 6px; margin: 1rem 0; }}
    code {{ background: #f4f4f4; padding: 2px 6px; border-radius: 4px; }}
    pre {{ background: #f4f4f4; padding: 1rem; overflow-x: auto; border-radius: 6px; }}
  </style>
</head>
<body>
{body}
</body>
</html>"""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    logger.info("HTML report saved to %s", output_path)
    return output_path
