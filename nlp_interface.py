"""
nlp_interface.py
================
Natural Language Interface for the AI Data Analyst Assistant.

This module maps free-text user queries to structured analysis intents without
requiring a heavyweight NLP library.  It uses keyword matching and lightweight
regex patterns — fast, dependency-free, and easy to extend.

For more sophisticated understanding (e.g. "which customers are most likely to
churn next quarter?") you can extend the ``IntentRouter`` with spaCy or a
transformer-based classifier.

Intent taxonomy
---------------
``stats``        — descriptive statistics, describe, summary.
``distribution`` — histogram, distribution, spread.
``correlation``  — correlation, relationship between columns.
``outlier``      — anomaly, outlier, unusual.
``regression``   — predict, forecast, regression.
``cluster``      — cluster, segment, group.
``top_n``        — top N, best, most.
``trend``        — trend, over time, time series.
``unknown``      — fallback.
"""

from __future__ import annotations

import re
import logging
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class ParsedQuery:
    """Structured representation of a user's natural-language query.

    Attributes
    ----------
    raw:
        The original query string.
    intent:
        Detected intent label (e.g. ``"stats"``, ``"regression"``).
    columns:
        Column names mentioned in the query (extracted heuristically).
    n:
        Numeric quantity parsed from the query (e.g. the 5 in "top 5").
    confidence:
        Float 0–1 reflecting how well the query matched the intent.
    extra:
        Arbitrary extra information the router may attach.
    """
    raw: str
    intent: str
    columns: list = field(default_factory=list)
    n: Optional[int] = None
    confidence: float = 0.0
    extra: dict = field(default_factory=dict)

    def __str__(self) -> str:
        return (
            f"Intent: {self.intent} (confidence={self.confidence:.2f}) | "
            f"Columns: {self.columns} | N: {self.n}"
        )


# ---------------------------------------------------------------------------
# Intent patterns
# ---------------------------------------------------------------------------

# Each entry: (intent_label, list_of_regex_patterns)
# Patterns are tried in order; the first match wins.
INTENT_PATTERNS: list[tuple[str, list[str]]] = [
    ("stats", [
        r"\b(summar|statistic|descri|overview|profile|info|mean|median|std|average)\w*",
        r"\bwhat does the data look like\b",
        r"\bdata profile\b",
    ]),
    ("distribution", [
        r"\b(histogram|distribut|spread|frequenc|densit)\w*",
        r"\bhow is .+ distributed\b",
    ]),
    ("correlation", [
        r"\b(correlat|relationship|assoc|related|heatmap)\w*",
        r"\bhow do .+ relate\b",
        r"\bwhich columns are (most|highly) related\b",
    ]),
    ("outlier", [
        r"\b(outlier|anomal|unusual|abnormal|detect|suspicious|weird)\w*",
        r"\bflag .+ row\w*\b",
    ]),
    ("regression", [
        r"\b(predict|forecast|regress|estimate|model)\w*",
        r"\bwhat will .+ be\b",
        r"\bimpact of .+ on\b",
    ]),
    ("classification", [
        r"\b(classif|categoris|categoriz|label|which class)\w*",
    ]),
    ("cluster", [
        r"\b(cluster|segment|group|partition)\w*",
        r"\bfind similar\b",
        r"\bhow many group\w*\b",
    ]),
    ("top_n", [
        r"\btop\s+(\d+)\b",
        r"\bbest\s+(\d+)\b",
        r"\bhighest\s+(\d+)\b",
        r"\blowest\s+(\d+)\b",
        r"\bbottom\s+(\d+)\b",
    ]),
    ("trend", [
        r"\b(trend|over time|time series|temporal|by month|by year|by date)\w*",
        r"\bhow did .+ change\b",
    ]),
    ("missing", [
        r"\b(missing|null|nan|empty|incomplete)\w*",
        r"\bwhich columns have\b.+\b(missing|null)\b",
    ]),
]


# ---------------------------------------------------------------------------
# Intent router
# ---------------------------------------------------------------------------

class IntentRouter:
    """Map a user query string to a :class:`ParsedQuery`.

    Parameters
    ----------
    column_names:
        List of column names in the current dataset.  The router uses these
        to extract column references from the query.
    """

    def __init__(self, column_names: Optional[list] = None) -> None:
        self.column_names = [c.lower() for c in (column_names or [])]

    def parse(self, query: str) -> ParsedQuery:
        """Parse a natural-language query into a :class:`ParsedQuery`.

        Parameters
        ----------
        query:
            Raw user query string.

        Returns
        -------
        ParsedQuery
        """
        q_lower = query.lower().strip()
        intent = "unknown"
        confidence = 0.0
        n_value = None

        for label, patterns in INTENT_PATTERNS:
            for pat in patterns:
                m = re.search(pat, q_lower)
                if m:
                    intent = label
                    confidence = 0.85
                    # Extract N for top_n intent
                    if label == "top_n" and m.lastindex:
                        try:
                            n_value = int(m.group(1))
                        except (IndexError, ValueError):
                            n_value = 5  # default
                    break
            if intent != "unknown":
                break

        # Extract N from phrases like "top 10", "5 clusters"
        if n_value is None:
            num_match = re.search(r"\b(\d+)\b", q_lower)
            if num_match:
                n_value = int(num_match.group(1))

        # Extract column references
        mentioned_columns = [
            col for col in self.column_names if col in q_lower
        ]

        result = ParsedQuery(
            raw=query,
            intent=intent,
            columns=mentioned_columns,
            n=n_value,
            confidence=confidence,
        )
        logger.debug("Parsed query: %s", result)
        return result

    def update_columns(self, column_names: list) -> None:
        """Update the list of known column names (call after loading new data)."""
        self.column_names = [c.lower() for c in column_names]


# ---------------------------------------------------------------------------
# Response formatter
# ---------------------------------------------------------------------------

def format_response(
    parsed: ParsedQuery,
    df_result=None,
    figure=None,
    text: Optional[str] = None,
) -> dict:
    """Package analysis results into a uniform response structure.

    Parameters
    ----------
    parsed:
        The :class:`ParsedQuery` that triggered this response.
    df_result:
        A DataFrame result (e.g. top-N rows, statistics table).
    figure:
        A matplotlib Figure associated with the result.
    text:
        A plain-text summary or explanation.

    Returns
    -------
    dict
        Keys: ``intent``, ``query``, ``text``, ``dataframe``, ``figure``.
    """
    return {
        "intent": parsed.intent,
        "query": parsed.raw,
        "text": text or "",
        "dataframe": df_result,
        "figure": figure,
    }


# ---------------------------------------------------------------------------
# Simple question answering dispatcher
# ---------------------------------------------------------------------------

def answer_query(
    query: str,
    df,
    router: Optional[IntentRouter] = None,
) -> dict:
    """High-level entry point: parse a query and dispatch to the right analysis.

    This function imports the EDA and AI modules lazily to avoid circular
    imports and to keep the NLP module self-contained when used standalone.

    Parameters
    ----------
    query:
        User's natural-language question.
    df:
        The currently loaded pandas DataFrame.
    router:
        An :class:`IntentRouter` instance.  If ``None``, a new one is created
        using the columns of *df*.

    Returns
    -------
    dict
        Formatted response from :func:`format_response`.
    """
    import pandas as pd
    from src import eda, ai_analysis  # lazy import

    if router is None:
        router = IntentRouter(column_names=df.columns.tolist())

    parsed = router.parse(query)
    logger.info("Answering query — intent=%s", parsed.intent)

    # Dispatch
    if parsed.intent == "stats":
        stats = eda.descriptive_stats(df)
        return format_response(parsed, df_result=stats, text="Here are the descriptive statistics.")

    elif parsed.intent == "distribution":
        col = parsed.columns[0] if parsed.columns else None
        cols = [col] if col else df.select_dtypes(include="number").columns.tolist()[:3]
        fig = eda.plot_histograms(df, columns=cols)
        return format_response(parsed, figure=fig, text=f"Distribution plot for: {', '.join(cols)}.")

    elif parsed.intent == "correlation":
        fig = eda.plot_correlation_heatmap(df)
        return format_response(parsed, figure=fig, text="Pairwise correlation heatmap.")

    elif parsed.intent == "outlier":
        result_df = ai_analysis.detect_anomalies(df)
        n_outliers = result_df["is_anomaly"].sum()
        num_cols = df.select_dtypes(include="number").columns.tolist()
        fig = None
        if len(num_cols) >= 2:
            fig = ai_analysis.plot_anomalies(result_df, num_cols[0], num_cols[1])
        return format_response(
            parsed,
            df_result=result_df[result_df["is_anomaly"]],
            figure=fig,
            text=f"Detected {n_outliers} anomalous row(s).",
        )

    elif parsed.intent == "cluster":
        n_clusters = parsed.n or 3
        result = ai_analysis.run_kmeans(df, n_clusters=n_clusters)
        num_cols = result["columns"]
        fig = None
        if len(num_cols) >= 2:
            fig = ai_analysis.plot_clusters(result, num_cols[0], num_cols[1])
        return format_response(
            parsed,
            df_result=result["cluster_centers"],
            figure=fig,
            text=f"KMeans clustering into {n_clusters} segments.",
        )

    elif parsed.intent == "top_n":
        n = parsed.n or 5
        num_cols = df.select_dtypes(include="number").columns.tolist()
        if num_cols:
            col = parsed.columns[0] if parsed.columns else num_cols[0]
            top = df.nlargest(n, col)
            return format_response(parsed, df_result=top, text=f"Top {n} rows by {col}.")
        return format_response(parsed, text="No numeric column found for ranking.")

    elif parsed.intent == "missing":
        missing = df.isnull().sum()
        missing = missing[missing > 0].to_frame("missing_count")
        missing["missing_pct"] = (missing["missing_count"] / len(df) * 100).round(2)
        return format_response(parsed, df_result=missing, text="Missing value summary.")

    else:
        return format_response(
            parsed,
            text=(
                f"I understood your query (intent: {parsed.intent}) but don't have a "
                "specific handler for it yet.  Try asking about 'statistics', 'distribution', "
                "'correlation', 'outliers', 'clusters', or 'top N'."
            ),
        )
