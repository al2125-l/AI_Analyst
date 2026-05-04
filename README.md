# 🤖 AI-Powered Data Analyst Assistant

> Upload a dataset, explore it visually, run AI analysis, and ask questions in plain English — all in one Streamlit app.

---

## Table of Contents
1. [Features](#features)
2. [Project Structure](#project-structure)
3. [Installation](#installation)
4. [Usage](#usage)
5. [Module Reference](#module-reference)
6. [AI Concepts Explained](#ai-concepts-explained)
7. [Development Guide](#development-guide)
8. [GitHub Deployment](#github-deployment)
9. [License](#license)

---

## Features

| Feature | Details |
|---------|---------|
| 📥 **Data Loading** | CSV, Excel (.xlsx / .xls), JSON — auto-detected by extension |
| 🧹 **Cleaning** | Missing-value imputation (mean / median / mode / constant / drop), outlier handling (IQR / Z-score), duplicate removal, dtype inference |
| 📊 **EDA** | Descriptive stats, histograms with KDE, box plots, scatter explorer, correlation heatmap |
| 🤖 **AI Analysis** | Isolation Forest anomaly detection, KMeans clustering with elbow curve, Random Forest / Linear regression |
| 💬 **Natural Language** | Ask questions like *"Find outliers"* or *"Top 10 rows by revenue"* — no code required |
| 📄 **Reporting** | One-click Markdown report with downloadable HTML export |

---

## Project Structure

```
ai_data_analyst/
├── data/                   # Sample / uploaded data files (git-ignored)
├── src/
│   ├── __init__.py
│   ├── data_loader.py      # Loading, cleaning, and preprocessing
│   ├── eda.py              # Exploratory Data Analysis
│   ├── ai_analysis.py      # ML models and anomaly detection
│   ├── nlp_interface.py    # Natural language query parsing
│   └── reporting.py        # Report and chart generation
├── tests/
│   ├── __init__.py
│   └── test_data_loader.py # Unit tests (pytest)
├── main.py                 # Streamlit application entry point
├── requirements.txt        # Python dependencies
├── .gitignore
└── README.md
```

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/ai-data-analyst.git
cd ai-data-analyst
```

### 2. Create a virtual environment

```bash
# Using venv (built-in)
python -m venv .venv
source .venv/bin/activate          # macOS / Linux
.venv\Scripts\activate             # Windows PowerShell

# OR using conda
conda create -n analyst python=3.11
conda activate analyst
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. (Optional) Install development tools

```bash
pip install pytest flake8 black
```

---

## Usage

### Launch the Streamlit app

```bash
streamlit run main.py
```

Then open [http://localhost:8501](http://localhost:8501) in your browser.

### App workflow

1. **Upload a file** — CSV, Excel, or JSON via the sidebar.
2. **Configure preprocessing** — choose imputation and outlier strategies.
3. **Explore** — use the EDA tab for statistics and charts.
4. **Analyse** — switch to AI Analysis for anomalies, clusters, or regression.
5. **Ask questions** — type natural-language queries in the *Ask a Question* tab.
6. **Download report** — generate and export a Markdown / HTML report.

### Use modules in your own scripts

```python
from src.data_loader import load_file, preprocess
from src.eda import run_full_eda
from src.ai_analysis import detect_anomalies, run_kmeans

df = load_file("data/sales.csv")
df_clean = preprocess(df)

eda = run_full_eda(df_clean)
print(eda["stats"])

df_anom = detect_anomalies(df_clean, contamination=0.05)
print(df_anom[df_anom["is_anomaly"]])
```

---

## Module Reference

### `src/data_loader.py`

| Function | Purpose |
|----------|---------|
| `load_csv(path)` | Load a CSV file |
| `load_excel(path, sheet_name)` | Load an Excel sheet |
| `load_json(path)` | Load a JSON file |
| `load_file(path)` | Auto-detect format and load |
| `handle_missing_values(df, strategy)` | Impute or drop NaNs |
| `convert_dtypes(df)` | Infer and coerce column types |
| `remove_duplicates(df, subset)` | Drop duplicate rows |
| `detect_and_handle_outliers(df, method, action)` | IQR or Z-score outlier handling |
| `profile_dataframe(df)` | Generate a data-quality profile dict |
| `preprocess(df, ...)` | Run the full cleaning pipeline |

### `src/eda.py`

| Function | Returns |
|----------|---------|
| `descriptive_stats(df)` | Extended stats DataFrame |
| `categorical_summary(df)` | Dict of value counts per column |
| `correlation_matrix(df, method)` | Square correlation DataFrame |
| `plot_correlation_heatmap(df)` | Matplotlib Figure |
| `plot_histograms(df, columns)` | Matplotlib Figure |
| `plot_boxplots(df, columns)` | Matplotlib Figure |
| `plot_scatter(df, x, y, hue)` | Matplotlib Figure |
| `plot_pairplot(df, columns, hue)` | Matplotlib Figure |
| `plot_value_counts(df, column)` | Matplotlib Figure |
| `run_full_eda(df)` | Dict of all EDA artefacts |

### `src/ai_analysis.py`

| Function | Purpose |
|----------|---------|
| `train_regression(df, target, model_type)` | Fit and evaluate a regression model |
| `plot_regression_results(result)` | Actual vs predicted + feature importance |
| `train_classification(df, target, model_type)` | Fit and evaluate a classifier |
| `plot_classification_results(result)` | Confusion matrix + feature importance |
| `detect_anomalies(df, contamination)` | Isolation Forest; adds `is_anomaly` column |
| `plot_anomalies(df, x, y)` | Scatter plot with anomalies highlighted |
| `run_kmeans(df, n_clusters)` | KMeans clustering; adds `cluster` column |
| `plot_elbow(df, max_k)` | Elbow curve for choosing k |
| `plot_clusters(result, x, y)` | Cluster scatter plot |

### `src/nlp_interface.py`

| Class / Function | Purpose |
|-----------------|---------|
| `IntentRouter(column_names)` | Instantiate the query parser |
| `IntentRouter.parse(query)` | Return a `ParsedQuery` dataclass |
| `answer_query(query, df, router)` | Parse + dispatch + return response dict |
| `format_response(parsed, ...)` | Package results into a uniform dict |

### `src/reporting.py`

| Function | Purpose |
|----------|---------|
| `save_figure(fig, path)` | Save matplotlib Figure to disk |
| `plotly_histogram(df, column)` | Interactive histogram |
| `plotly_scatter(df, x, y)` | Interactive scatter |
| `plotly_correlation_heatmap(df)` | Interactive heatmap |
| `plotly_bar(df, x, y)` | Interactive bar chart |
| `generate_markdown_report(df, ...)` | Build Markdown report string |
| `save_markdown_report(text, path)` | Write report to .md file |
| `export_html_report(text, path)` | Export self-contained HTML |

---

## AI Concepts Explained

### Isolation Forest (Anomaly Detection)
Isolation Forest is an unsupervised algorithm that detects anomalies by randomly
isolating data points.  It builds many random decision trees; anomalies are
isolated in fewer splits than normal points, giving them lower anomaly scores.
`contamination` controls the expected fraction of outliers.

**Key hyperparameters:**
- `contamination` — expected anomaly rate (0.05 = 5%).
- `n_estimators` — number of isolation trees (default 100).

### KMeans Clustering
KMeans partitions data into *k* clusters by iteratively assigning each point to
the nearest centroid and recomputing centroids.  Use the elbow curve to select *k*:
the optimal value is where adding more clusters yields diminishing returns in
reducing inertia (within-cluster sum of squared distances).

**Key hyperparameters:**
- `n_clusters` — number of segments.
- `n_init` — number of random starts (use `"auto"` in scikit-learn ≥1.4).

### Random Forest Regression / Classification
An ensemble of decision trees where each tree is trained on a bootstrapped
sample of the data using a random subset of features.  The final prediction
is the average (regression) or majority vote (classification) across all trees.
Feature importances measure the mean decrease in impurity attributable to each
feature.

### Linear / Logistic Regression
Linear regression fits a line (hyperplane) minimising the sum of squared
residuals between predicted and actual values.  Logistic regression applies
a sigmoid function to produce class probabilities — it is a classification
algorithm despite the name.

---

## Development Guide

### Run the test suite

```bash
pytest tests/ -v
```

### Lint with flake8

```bash
flake8 src/ main.py --max-line-length=100
```

### Format with black

```bash
black src/ main.py
```

### VS Code settings (`.vscode/settings.json`)

```json
{
  "python.linting.flake8Enabled": true,
  "python.formatting.provider": "black",
  "editor.formatOnSave": true,
  "python.testing.pytestEnabled": true
}
```

---

## GitHub Deployment

```bash
# 1. Initialise Git
git init
git add .
git commit -m "feat: initial project — data analyst assistant"

# 2. Create a repo on GitHub (via the UI or CLI)
gh repo create ai-data-analyst --public --source=. --remote=origin

# 3. Push
git push -u origin main
```

For continuous deployment on Streamlit Community Cloud:
1. Push your repo to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) and connect your repo.
3. Set the main file to `main.py`.
4. Click **Deploy**.

---

## License

MIT License — see `LICENSE` for details.
