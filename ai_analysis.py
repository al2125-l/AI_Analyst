"""
ai_analysis.py
==============
AI / Machine-Learning analysis module for the AI Data Analyst Assistant.

Provides three analysis tracks that can be used independently:

Track A — Regression
    Train a LinearRegression or RandomForestRegressor on a numeric target.

Track B — Classification
    Train a LogisticRegression or RandomForestClassifier on a categorical target.

Track C — Anomaly Detection
    Use IsolationForest to flag unusual rows without needing labelled data.

Track D — Clustering
    KMeans clustering for unsupervised segment discovery.

Each function returns a plain Python dict (or a DataFrame for predictions)
so results are easy to display in any UI layer.
"""

from __future__ import annotations

import logging
from typing import Optional, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def _prepare_features(
    df: pd.DataFrame,
    target: str,
    drop_cols: Optional[list] = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Split a DataFrame into feature matrix X and target series y.

    - Drops the target column and any explicitly listed columns.
    - One-hot-encodes categorical features.
    - Fills remaining NaNs with column means (numeric) / mode (object).
    """
    drop_cols = (drop_cols or []) + [target]
    X = df.drop(columns=drop_cols, errors="ignore")

    # Encode categoricals
    X = pd.get_dummies(X, drop_first=True)

    # Fill missing values
    X = X.fillna(X.mean(numeric_only=True))

    y = df[target].copy()
    return X, y


# ---------------------------------------------------------------------------
# Track A — Regression
# ---------------------------------------------------------------------------

def train_regression(
    df: pd.DataFrame,
    target: str,
    model_type: str = "random_forest",
    test_size: float = 0.2,
    random_state: int = 42,
    drop_cols: Optional[list] = None,
) -> dict:
    """Train a regression model and evaluate it on a hold-out set.

    Parameters
    ----------
    df:
        Input DataFrame containing features and target.
    target:
        Name of the numeric target column.
    model_type:
        ``"linear"`` for LinearRegression or ``"random_forest"`` for RandomForestRegressor.
    test_size:
        Fraction of data reserved for testing.
    random_state:
        Random seed for reproducibility.
    drop_cols:
        Additional columns to exclude from features.

    Returns
    -------
    dict
        Keys: ``model``, ``feature_names``, ``metrics`` (mae, mse, rmse, r2),
        ``predictions`` (DataFrame with actual vs predicted),
        ``feature_importance`` (if available).
    """
    X, y = _prepare_features(df, target, drop_cols)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    if model_type == "linear":
        model = LinearRegression()
    else:
        model = RandomForestRegressor(n_estimators=100, random_state=random_state)

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    metrics = {
        "mae": float(mean_absolute_error(y_test, y_pred)),
        "mse": float(mean_squared_error(y_test, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
        "r2": float(r2_score(y_test, y_pred)),
    }

    predictions = pd.DataFrame({"actual": y_test.values, "predicted": y_pred})

    result = {
        "model": model,
        "model_type": model_type,
        "target": target,
        "feature_names": X.columns.tolist(),
        "metrics": metrics,
        "predictions": predictions,
    }

    if hasattr(model, "feature_importances_"):
        fi = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
        result["feature_importance"] = fi

    logger.info(
        "Regression (%s) — R²=%.4f, RMSE=%.4f", model_type, metrics["r2"], metrics["rmse"]
    )
    return result


def plot_regression_results(result: dict) -> Figure:
    """Plot actual vs predicted values and (if available) feature importances.

    Parameters
    ----------
    result:
        Dict returned by :func:`train_regression`.

    Returns
    -------
    Figure
    """
    has_fi = "feature_importance" in result
    fig, axes = plt.subplots(1, 2 if has_fi else 1, figsize=(12 if has_fi else 6, 5), dpi=120)
    if not has_fi:
        axes = [axes]

    # Actual vs Predicted scatter
    preds = result["predictions"]
    axes[0].scatter(preds["actual"], preds["predicted"], alpha=0.6, color="#4C72B0", edgecolors="white", s=40)
    lims = [min(preds.min()), max(preds.max())]
    axes[0].plot(lims, lims, "r--", linewidth=1.5, label="Perfect fit")
    axes[0].set_xlabel("Actual")
    axes[0].set_ylabel("Predicted")
    axes[0].set_title(f"Actual vs Predicted — {result['target']}")
    m = result["metrics"]
    axes[0].text(
        0.05, 0.95,
        f"R² = {m['r2']:.3f}\nRMSE = {m['rmse']:.3f}",
        transform=axes[0].transAxes, va="top", fontsize=10,
        bbox={"boxstyle": "round", "fc": "white", "alpha": 0.8},
    )
    axes[0].legend()

    # Feature importances
    if has_fi:
        fi = result["feature_importance"].head(15)
        fi[::-1].plot(kind="barh", ax=axes[1], color="#DD8452")
        axes[1].set_title("Top Feature Importances")
        axes[1].set_xlabel("Importance")

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Track B — Classification
# ---------------------------------------------------------------------------

def train_classification(
    df: pd.DataFrame,
    target: str,
    model_type: str = "random_forest",
    test_size: float = 0.2,
    random_state: int = 42,
    drop_cols: Optional[list] = None,
) -> dict:
    """Train a classification model and evaluate it on a hold-out set.

    Parameters
    ----------
    df:
        Input DataFrame.
    target:
        Name of the categorical target column.
    model_type:
        ``"logistic"`` or ``"random_forest"``.
    test_size:
        Fraction of data for testing.
    random_state:
        Random seed.
    drop_cols:
        Columns to exclude from features.

    Returns
    -------
    dict
        Keys: ``model``, ``metrics``, ``classification_report``,
        ``confusion_matrix``, ``feature_importance``.
    """
    X, y = _prepare_features(df, target, drop_cols)

    # Encode string labels
    le = LabelEncoder()
    y_enc = le.fit_transform(y.astype(str))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=test_size, random_state=random_state, stratify=y_enc
    )

    if model_type == "logistic":
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
        model = LogisticRegression(max_iter=1000, random_state=random_state)
    else:
        scaler = None
        model = RandomForestClassifier(n_estimators=100, random_state=random_state)

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=le.classes_, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)

    result = {
        "model": model,
        "label_encoder": le,
        "scaler": scaler,
        "model_type": model_type,
        "target": target,
        "feature_names": X.columns.tolist(),
        "classes": le.classes_.tolist(),
        "metrics": {"accuracy": float(acc)},
        "classification_report": report,
        "confusion_matrix": cm,
    }

    if hasattr(model, "feature_importances_"):
        fi = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
        result["feature_importance"] = fi

    logger.info("Classification (%s) — accuracy=%.4f", model_type, acc)
    return result


def plot_classification_results(result: dict) -> Figure:
    """Plot the confusion matrix and (optionally) feature importances.

    Parameters
    ----------
    result:
        Dict returned by :func:`train_classification`.

    Returns
    -------
    Figure
    """
    import seaborn as sns
    has_fi = "feature_importance" in result
    fig, axes = plt.subplots(1, 2 if has_fi else 1, figsize=(12 if has_fi else 6, 5), dpi=120)
    if not has_fi:
        axes = [axes]

    # Confusion matrix
    cm = result["confusion_matrix"]
    labels = result["classes"]
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=labels, yticklabels=labels, ax=axes[0],
        linewidths=0.5, square=True,
    )
    axes[0].set_title(f"Confusion Matrix — {result['target']}")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")

    if has_fi:
        result["feature_importance"].head(15)[::-1].plot(kind="barh", ax=axes[1], color="#4C72B0")
        axes[1].set_title("Top Feature Importances")
        axes[1].set_xlabel("Importance")

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Track C — Anomaly Detection
# ---------------------------------------------------------------------------

def detect_anomalies(
    df: pd.DataFrame,
    contamination: float = 0.05,
    random_state: int = 42,
) -> pd.DataFrame:
    """Flag anomalous rows using Isolation Forest.

    Isolation Forest isolates observations by randomly selecting a feature
    and then randomly selecting a split value.  Anomalies are isolated faster
    (fewer splits needed) and receive lower anomaly scores.

    Parameters
    ----------
    df:
        Input DataFrame.  Only numeric columns are used for detection.
    contamination:
        Expected proportion of anomalies in the data (0–0.5).
    random_state:
        Random seed.

    Returns
    -------
    pd.DataFrame
        Original DataFrame with two new columns:
        - ``anomaly_score`` — continuous anomaly score (lower = more anomalous).
        - ``is_anomaly``    — boolean flag.
    """
    num_df = df.select_dtypes(include="number").fillna(df.select_dtypes(include="number").mean())
    if num_df.empty:
        raise ValueError("Anomaly detection requires at least one numeric column.")

    model = IsolationForest(contamination=contamination, random_state=random_state)
    model.fit(num_df)

    scores = model.decision_function(num_df)   # higher = more normal
    preds = model.predict(num_df)              # -1 = anomaly, 1 = normal

    result = df.copy()
    result["anomaly_score"] = scores
    result["is_anomaly"] = preds == -1

    n_anomalies = result["is_anomaly"].sum()
    logger.info(
        "Isolation Forest detected %d anomalie(s) (%.1f%% of %d rows).",
        n_anomalies, 100 * n_anomalies / len(df), len(df),
    )
    return result


def plot_anomalies(df_with_anomalies: pd.DataFrame, x: str, y: str) -> Figure:
    """Visualise detected anomalies on a 2-D scatter plot.

    Parameters
    ----------
    df_with_anomalies:
        DataFrame returned by :func:`detect_anomalies`.
    x:
        Column for the horizontal axis.
    y:
        Column for the vertical axis.

    Returns
    -------
    Figure
    """
    fig, ax = plt.subplots(figsize=(8, 5), dpi=120)
    normal = df_with_anomalies[~df_with_anomalies["is_anomaly"]]
    anomaly = df_with_anomalies[df_with_anomalies["is_anomaly"]]

    ax.scatter(normal[x], normal[y], alpha=0.5, label="Normal", color="#4C72B0", s=30)
    ax.scatter(anomaly[x], anomaly[y], alpha=0.9, label="Anomaly", color="#C44E52", marker="X", s=80)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(f"Anomaly Detection — {x} vs {y}")
    ax.legend()
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Track D — Clustering
# ---------------------------------------------------------------------------

def run_kmeans(
    df: pd.DataFrame,
    n_clusters: int = 3,
    random_state: int = 42,
    columns: Optional[list] = None,
) -> dict:
    """Segment the dataset into *k* clusters using KMeans.

    Parameters
    ----------
    df:
        Input DataFrame.
    n_clusters:
        Number of clusters.
    random_state:
        Random seed.
    columns:
        Numeric columns to use.  ``None`` uses all numeric columns.

    Returns
    -------
    dict
        Keys: ``model``, ``labels``, ``cluster_centers``,
        ``inertia``, ``df_with_clusters``.
    """
    columns = columns or df.select_dtypes(include="number").columns.tolist()
    X = df[columns].fillna(df[columns].mean())

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init="auto")
    model.fit(X_scaled)

    df_out = df.copy()
    df_out["cluster"] = model.labels_

    centers_original = pd.DataFrame(
        scaler.inverse_transform(model.cluster_centers_), columns=columns
    )

    logger.info(
        "KMeans clustering — %d clusters, inertia=%.2f", n_clusters, model.inertia_
    )
    return {
        "model": model,
        "scaler": scaler,
        "columns": columns,
        "labels": model.labels_,
        "cluster_centers": centers_original,
        "inertia": float(model.inertia_),
        "df_with_clusters": df_out,
    }


def plot_elbow(
    df: pd.DataFrame,
    max_k: int = 10,
    columns: Optional[list] = None,
    random_state: int = 42,
) -> Figure:
    """Plot the KMeans elbow curve to help choose the optimal *k*.

    Parameters
    ----------
    df:
        Input DataFrame.
    max_k:
        Maximum number of clusters to evaluate.
    columns:
        Numeric columns to use.
    random_state:
        Random seed.

    Returns
    -------
    Figure
    """
    columns = columns or df.select_dtypes(include="number").columns.tolist()
    X = StandardScaler().fit_transform(df[columns].fillna(df[columns].mean()))

    inertias = []
    k_range = range(1, max_k + 1)
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=random_state, n_init="auto")
        km.fit(X)
        inertias.append(km.inertia_)

    fig, ax = plt.subplots(figsize=(7, 4), dpi=120)
    ax.plot(list(k_range), inertias, marker="o", color="#4C72B0")
    ax.set_xlabel("Number of Clusters (k)")
    ax.set_ylabel("Inertia (Within-cluster SSE)")
    ax.set_title("KMeans Elbow Curve")
    ax.set_xticks(list(k_range))
    fig.tight_layout()
    return fig


def plot_clusters(result: dict, x: str, y: str) -> Figure:
    """Scatter plot coloured by cluster assignment.

    Parameters
    ----------
    result:
        Dict returned by :func:`run_kmeans`.
    x:
        Column for the horizontal axis.
    y:
        Column for the vertical axis.

    Returns
    -------
    Figure
    """
    import seaborn as sns
    df_c = result["df_with_clusters"]
    centers = result["cluster_centers"]

    fig, ax = plt.subplots(figsize=(8, 5), dpi=120)
    palette = sns.color_palette("tab10", n_colors=df_c["cluster"].nunique())
    sns.scatterplot(data=df_c, x=x, y=y, hue="cluster", palette=palette, alpha=0.6, ax=ax)
    ax.scatter(centers[x], centers[y], marker="*", s=200, color="black", zorder=5, label="Centroids")
    ax.set_title(f"KMeans Clusters — {x} vs {y}")
    ax.legend(title="Cluster")
    fig.tight_layout()
    return fig
