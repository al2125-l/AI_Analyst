"""
main.py
=======
AI-Powered Data Analyst Assistant — Streamlit application entry point.

Run with:
    streamlit run main.py

The app provides a sidebar for data upload and configuration, and a main panel
that presents EDA, AI analysis, and NLP query results in tabs.
"""

from __future__ import annotations

import io
import logging
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

# Ensure the project root is on sys.path when running directly.
ROOT = Path(__file__).parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_loader import load_file, preprocess, profile_dataframe
from src.eda import run_full_eda, plot_scatter, plot_value_counts
from src.ai_analysis import (
    detect_anomalies,
    plot_anomalies,
    run_kmeans,
    plot_clusters,
    plot_elbow,
    train_regression,
    plot_regression_results,
)
from src.nlp_interface import IntentRouter, answer_query
from src.reporting import (
    generate_markdown_report,
    plotly_histogram,
    plotly_scatter,
    plotly_correlation_heatmap,
    plotly_box,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger("main")

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Data Analyst Assistant",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Sidebar — data upload & settings
# ---------------------------------------------------------------------------
st.sidebar.title("📊 AI Data Analyst")
st.sidebar.markdown("---")

uploaded_file = st.sidebar.file_uploader(
    "Upload a dataset",
    type=["csv", "xlsx", "xls", "json"],
    help="Supported formats: CSV, Excel, JSON",
)

st.sidebar.subheader("Preprocessing options")
missing_strategy = st.sidebar.selectbox(
    "Missing value strategy",
    ["mean", "median", "mode", "drop", "constant"],
    index=0,
)
outlier_method = st.sidebar.selectbox("Outlier method", ["iqr", "zscore"])
outlier_action = st.sidebar.selectbox("Outlier action", ["clip", "drop"])

st.sidebar.markdown("---")
st.sidebar.info(
    "Upload a file, explore your data in the tabs, then ask questions in the "
    "**Natural Language** tab."
)

# ---------------------------------------------------------------------------
# Load and cache data
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner="Loading and preprocessing data …")
def load_and_preprocess(file_bytes: bytes, filename: str, missing_strategy, outlier_method, outlier_action) -> pd.DataFrame:
    """Load uploaded file and run the preprocessing pipeline."""
    ext = Path(filename).suffix.lower()
    # Write bytes to a temp path so the loaders can read it.
    import tempfile, os
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name
    try:
        df_raw = load_file(tmp_path)
    finally:
        os.unlink(tmp_path)
    return preprocess(df_raw, missing_strategy=missing_strategy,
                      outlier_method=outlier_method, outlier_action=outlier_action)


# ---------------------------------------------------------------------------
# Main panel
# ---------------------------------------------------------------------------
st.title("🤖 AI-Powered Data Analyst Assistant")

if uploaded_file is None:
    st.info("👈  Upload a dataset in the sidebar to get started.")
    st.markdown("""
    ### What this assistant can do
    | Feature | Description |
    |---------|-------------|
    | 📥 **Data Loading** | CSV, Excel, JSON — auto-detected |
    | 🧹 **Cleaning** | Missing values, outliers, duplicates |
    | 📈 **EDA** | Statistics, histograms, box plots, heatmaps |
    | 🤖 **AI Analysis** | Anomaly detection, clustering, regression |
    | 💬 **NLP Queries** | Ask questions in plain English |
    | 📄 **Reporting** | Download a Markdown / HTML report |
    """)
    st.stop()

# Load data
df = load_and_preprocess(
    uploaded_file.getvalue(),
    uploaded_file.name,
    missing_strategy,
    outlier_method,
    outlier_action,
)

st.success(f"✅  Loaded **{uploaded_file.name}** — {df.shape[0]:,} rows × {df.shape[1]} columns")

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_overview, tab_eda, tab_ai, tab_nlp, tab_report = st.tabs(
    ["📋 Overview", "📊 EDA", "🤖 AI Analysis", "💬 Ask a Question", "📄 Report"]
)

# ── Tab 1: Overview ────────────────────────────────────────────────────────
with tab_overview:
    st.subheader("Data Preview")
    st.dataframe(df.head(50), use_container_width=True)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Rows", f"{df.shape[0]:,}")
    col2.metric("Columns", df.shape[1])
    col3.metric("Numeric cols", len(df.select_dtypes(include="number").columns))
    col4.metric("Missing cells", f"{df.isnull().sum().sum():,}")

    st.subheader("Column types")
    dtype_df = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing": df.isnull().sum(),
        "missing%": (df.isnull().mean() * 100).round(2),
        "nunique": df.nunique(),
    })
    st.dataframe(dtype_df, use_container_width=True)

    profile = profile_dataframe(df)
    with st.expander("Full data profile"):
        st.json(profile)

# ── Tab 2: EDA ─────────────────────────────────────────────────────────────
with tab_eda:
    st.subheader("Descriptive Statistics")
    from src.eda import descriptive_stats
    st.dataframe(descriptive_stats(df), use_container_width=True)

    num_cols = df.select_dtypes(include="number").columns.tolist()
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

    if num_cols:
        st.subheader("Distributions")
        from src.eda import plot_histograms, plot_boxplots
        st.pyplot(plot_histograms(df, columns=num_cols[:9]), use_container_width=True)
        st.pyplot(plot_boxplots(df, columns=num_cols[:9]), use_container_width=True)

    if len(num_cols) >= 2:
        st.subheader("Correlation Heatmap")
        corr_fig = plotly_correlation_heatmap(df)
        if corr_fig:
            st.plotly_chart(corr_fig, use_container_width=True)
        else:
            from src.eda import plot_correlation_heatmap
            st.pyplot(plot_correlation_heatmap(df), use_container_width=True)

        st.subheader("Scatter Plot Explorer")
        c1, c2, c3 = st.columns(3)
        x_col = c1.selectbox("X axis", num_cols, key="scatter_x")
        y_col = c2.selectbox("Y axis", num_cols, index=min(1, len(num_cols) - 1), key="scatter_y")
        hue_col = c3.selectbox("Colour by (optional)", ["None"] + cat_cols, key="scatter_hue")
        hue = None if hue_col == "None" else hue_col
        scatter_fig = plotly_scatter(df, x_col, y_col, color=hue, trendline=(hue is None))
        if scatter_fig:
            st.plotly_chart(scatter_fig, use_container_width=True)

    if cat_cols:
        st.subheader("Categorical Value Counts")
        col_choice = st.selectbox("Select column", cat_cols, key="vc_col")
        st.pyplot(plot_value_counts(df, col_choice), use_container_width=True)

# ── Tab 3: AI Analysis ─────────────────────────────────────────────────────
with tab_ai:
    ai_mode = st.selectbox(
        "Choose analysis type",
        ["Anomaly Detection", "Clustering (KMeans)", "Regression"],
    )

    if ai_mode == "Anomaly Detection":
        st.subheader("Anomaly Detection — Isolation Forest")
        contamination = st.slider("Expected anomaly proportion", 0.01, 0.2, 0.05, 0.01)
        if st.button("Detect anomalies"):
            with st.spinner("Running Isolation Forest …"):
                df_anom = detect_anomalies(df, contamination=contamination)
            n = df_anom["is_anomaly"].sum()
            st.info(f"Detected **{n}** anomalous row(s) ({100*n/len(df):.1f}%)")
            st.dataframe(df_anom[df_anom["is_anomaly"]], use_container_width=True)
            num_cols = df.select_dtypes(include="number").columns.tolist()
            if len(num_cols) >= 2:
                c1, c2 = st.columns(2)
                x_a = c1.selectbox("X", num_cols, key="anom_x")
                y_a = c2.selectbox("Y", num_cols, index=1, key="anom_y")
                st.pyplot(plot_anomalies(df_anom, x_a, y_a), use_container_width=True)

    elif ai_mode == "Clustering (KMeans)":
        st.subheader("KMeans Clustering")
        num_cols = df.select_dtypes(include="number").columns.tolist()
        k = st.slider("Number of clusters (k)", 2, 10, 3)
        if st.button("Run clustering"):
            with st.spinner("Clustering …"):
                result = run_kmeans(df, n_clusters=k)
            st.success(f"Inertia: {result['inertia']:.2f}")
            st.dataframe(result["cluster_centers"], use_container_width=True)
            if len(num_cols) >= 2:
                c1, c2 = st.columns(2)
                x_c = c1.selectbox("X axis", num_cols, key="cl_x")
                y_c = c2.selectbox("Y axis", num_cols, index=1, key="cl_y")
                st.pyplot(plot_clusters(result, x_c, y_c), use_container_width=True)
            st.subheader("Elbow curve")
            st.pyplot(plot_elbow(df, max_k=10), use_container_width=True)

    else:  # Regression
        st.subheader("Regression Analysis")
        num_cols = df.select_dtypes(include="number").columns.tolist()
        if not num_cols:
            st.warning("No numeric columns available for regression.")
        else:
            target = st.selectbox("Target column (what to predict)", num_cols, key="reg_target")
            model_type = st.radio("Model", ["random_forest", "linear"], horizontal=True)
            if st.button("Train model"):
                with st.spinner("Training …"):
                    result = train_regression(df, target=target, model_type=model_type)
                m = result["metrics"]
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("R²", f"{m['r2']:.3f}")
                c2.metric("RMSE", f"{m['rmse']:.3f}")
                c3.metric("MAE", f"{m['mae']:.3f}")
                c4.metric("MSE", f"{m['mse']:.3f}")
                st.pyplot(plot_regression_results(result), use_container_width=True)

# ── Tab 4: NLP ─────────────────────────────────────────────────────────────
with tab_nlp:
    st.subheader("Ask a question about your data")
    st.markdown(
        "Try: *'Show me the top 10 rows by revenue'* · *'Find outliers'* · "
        "*'What are the correlations?'* · *'Cluster into 4 groups'*"
    )
    router = IntentRouter(column_names=df.columns.tolist())
    query = st.text_input("Your question", placeholder="e.g. Show me the distribution of age")

    if query:
        with st.spinner("Analysing …"):
            response = answer_query(query, df, router=router)

        st.markdown(f"**Intent detected:** `{response['intent']}`")
        if response["text"]:
            st.info(response["text"])
        if response["dataframe"] is not None:
            st.dataframe(response["dataframe"], use_container_width=True)
        if response["figure"] is not None:
            st.pyplot(response["figure"], use_container_width=True)

# ── Tab 5: Report ──────────────────────────────────────────────────────────
with tab_report:
    st.subheader("Generate Report")
    dataset_name = st.text_input("Dataset name for the report", value=uploaded_file.name)
    if st.button("Generate Markdown report"):
        with st.spinner("Generating …"):
            eda_results = run_full_eda(df)
        report_md = generate_markdown_report(df, eda_results=eda_results, dataset_name=dataset_name)
        st.download_button(
            "⬇️  Download Markdown report",
            data=report_md,
            file_name="analysis_report.md",
            mime="text/markdown",
        )
        with st.expander("Preview report"):
            st.markdown(report_md)
