# Corporate Financial Risk Assessment
### Next-Year Operating Cash Flow Forecasting

An end-to-end machine learning project that transforms original SEC EDGAR financial disclosures into a structured dataset, financial indicators, time-aware machine learning experiments, and an interactive cash-flow assessment dashboard.

**Objective:** predict whether a company's operating cash flow (CFO) will be negative in the following fiscal year, using only financial information available at the time of the prediction.

> **Key result:** Gradient Boosting achieves a **94.44% ROC-AUC** and **88.68% accuracy** on 159 chronologically held-out financial reports. A single-ratio baseline achieves 93.92% ROC-AUC, highlighting the importance of comparing machine learning against strong financial benchmarks.

## Project Highlights

- Financial data collected from publicly available SEC EDGAR disclosures.
- Relational database design and SQL-based financial feature engineering.
- Exploratory data analysis and visualization of financial ratios, missing values, outliers, and temporal patterns.
- Leakage-aware chronological splitting, including a purge for unavailable future labels.
- Reusable scikit-learn preprocessing pipeline with model comparison and threshold selection.
- Interactive Streamlit dashboard for company-level assessment, financial analytics, report exploration, and model validation.

## Data and Target

The original collection covers annual filings from 2020–2024. The resulting modeling dataset contains **602 eligible prediction records across 201 companies**, with 13 financial input features.

| Dataset statistic | Value |
|---|---:|
| Financial prediction records | 602 |
| Unique companies | 201 |
| Input features | 13 |
| Next-year negative CFO (class 1) | 288 |
| Next-year non-negative CFO (class 0) | 314 |

The target, `target_negative_cfo`, represents the observed sign of operating cash flow in the following fiscal year:

- **0:** non-negative operating cash flow
- **1:** negative operating cash flow

Negative operating cash flow is an indicator of potential cash-flow pressure, not a diagnosis of insolvency or bankruptcy.

### Financial features

| Category | Features |
|---|---|
| Profitability | Return on assets, return on equity, net profit margin, retained earnings / assets |
| Cash flow and liquidity | CFO / assets, current CFO sign, cash / assets, current ratio, working capital / assets |
| Capital structure | Liabilities / assets, equity / assets |
| Scale and efficiency | Total assets, asset turnover |

Identifiers (including CIK and accession number), the target, and future label-availability information are not used as model inputs.

## Architecture

```text
SEC EDGAR filings
       |
Data collection and normalization (Python)
       |
SQLite database and SQL financial ratios
       |
Processed financial dataset
       |
Jupyter Notebook: EDA and temporal ML experiments
       |
Preprocessing pipeline + trained classifier + fixed thresholds
       |
Streamlit dashboard
```

Financial data is normalized from original company filings. Financial-ratio views and the processed dataset preserve missing values, rather than treating unavailable financial information as zero.

## Machine Learning Methodology

1. **Exploratory data analysis:** missing-value analysis, univariate and bivariate analysis, IQR-based outlier inspection, Spearman correlation, and temporal analysis.
2. **Data cleaning and preprocessing:** median imputation with missing-value indicators, robust scaling, and preservation of potentially informative extreme financial values.
3. **Temporal splitting:** a holdout cutoff of 2023-01-01, with training labels required to be available before the relevant temporal cutoff.
4. **Model comparison:** Logistic Regression, Random Forest, Gradient Boosting, and Support Vector Machine (SVM).
5. **Threshold optimization:** compare model scores with financial baselines and select decision thresholds using validation data and balanced accuracy.
6. **Frozen test evaluation:** run the existing model, fitted preprocessing pipeline, and selected thresholds on the chronological holdout without retuning.

### Temporal split

| Outer dataset partition | Records |
|---|---:|
| Training-period cohort | 289 |
| Purged records (future labels cross the cutoff) | 154 |
| Final test set | 159 |

For the notebook's temporal validation experiment, the training-period cohort was further divided into 89 eligible fitting records and 58 validation records. The remaining 142 records were excluded from fitting because of the internal label-availability rule. This deliberately conservative approach limits leakage but reduces the effective training sample.

## Results

All metrics below come from the same **159-report chronological test set** (71 negative-CFO outcomes and 88 non-negative-CFO outcomes). The trained models and thresholds were frozen before evaluating this set.

| Method | Accuracy | Balanced accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Gradient Boosting | 88.68% | 88.55% | 87.32% | 87.32% | 87.32% | **94.44%** |
| CFO / Assets Baseline | 88.68% | 88.55% | **87.32%** | 87.32% | 87.32% | 93.92% |
| Current CFO Sign Baseline | 88.68% | **89.36%** | 81.93% | **95.77%** | **88.31%** | 89.36% |
| SVM | 82.39% | 83.00% | 75.90% | 88.73% | 81.82% | 89.95% |

The CFO / Assets baseline uses the negative of the current CFO-to-assets ratio as a continuous ranking score; the Current CFO Sign baseline uses the current cash-flow status as a binary prediction. Consequently, its AUC is based on a binary score.

### Gradient Boosting confusion matrix

| Actual / Predicted | Non-negative CFO | Negative CFO |
|---|---:|---:|
| Non-negative CFO | 79 | 9 |
| Negative CFO | 9 | 62 |

**Interpretation:** Gradient Boosting offers the highest observed ranking performance among the tested methods, while the current-sign baseline detects the greatest proportion of actual negative-CFO cases. The 0.52 percentage-point AUC difference between Gradient Boosting and the continuous ratio baseline is small and does not establish a statistically significant improvement.

The exported Gradient Boosting decision threshold is approximately **0.720443**, not the default 0.5. Model scores have not been independently calibrated and should not be interpreted as reliable probabilities.

## Interactive Dashboard

The Streamlit application (`app_v2.py`) makes the analytical workflow accessible without requiring users to write code.

| Page | Function |
|---|---|
| Risk Assessment | Select a company and historical filing, or enter financial indicators manually; obtain a forecast with the model score, fixed threshold, baseline comparisons, and historical outcome where available. |
| Portfolio Overview | Explore dataset coverage, temporal splits, financial indicator statistics and annual trends. |
| Financial Reports | Search by company name or CIK, filter historical financial reports, and download the filtered data. |
| Model Validation | Recompute held-out predictions, compare metrics, and inspect the confusion matrix and forecast-class distribution. |

The risk-assessment view includes selected non-negative and negative forecast examples and one-feature-at-a-time sensitivity checks. These are illustrative model diagnostics, not causal explanations or SHAP attributions.

## Getting Started

### 1. Expected project structure

```text
Corporate-Financial-Risk/
├── data/
│   └── processed/
│       └── ml_dataset.csv
├── artifacts/
│   ├── financial_risk_model.joblib
│   └── test_results.csv            # optional saved comparison
├── ml_models.ipynb
├── app_v2.py
└── README.md
```

Data collection, SQLite schema, and database-building scripts may also be included for recreating the dataset (`collect_v2.py`, `build_database.py`, `schema.sql`).

### 2. Install dependencies

Python **3.13** is recommended to match the training notebook. Use an isolated environment and the same scikit-learn version as the saved model (1.8.0).

```bash
python -m pip install pandas numpy scikit-learn==1.8.0 joblib streamlit
```

To explore or rerun the analysis notebook, also install its notebook and visualization dependencies:

```bash
python -m pip install jupyter matplotlib seaborn shap
```

### 3. Launch the dashboard

With the processed dataset and saved model in the paths above, run from the project root:

```bash
python -m streamlit run app_v2.py
```

Open the local address displayed in the terminal (typically http://localhost:8501). The app does not retrain the classifier or change the thresholds.

If the saved artifact is missing, execute the training, validation, and Model Export sections of `ml_models.ipynb` in order. Only load trusted Joblib artifacts created by your own project.

## Technology Stack

| Area | Tools |
|---|---|
| Data collection and storage | Python, SEC EDGAR, SQLite, SQL |
| Data processing and EDA | pandas, NumPy, Matplotlib, Seaborn |
| Machine learning | scikit-learn, Joblib |
| Development and visualization | Jupyter Notebook, Streamlit |

## Limitations and Future Work

- The effective fitting sample is small, and missing disclosures may introduce selection bias.
- Validation was used for threshold selection and is not an independent final test. Earlier EDA inspected the training-period cohort, including records later used for validation.
- Companies may appear in both earlier and later periods; chronological test performance does not establish generalization to entirely unseen issuers.
- The model score is not a calibrated probability. The dashboard's sensitivity checks do not prove causation.
- Additional data, expanding-window validation, uncertainty estimates, probability calibration, and external prospective evaluation could strengthen the research.

This project is intended for educational and portfolio demonstration purposes. It does not provide investment advice, credit approval decisions, or a comprehensive financial-health rating.

## Data Source

The financial statements were derived from publicly available original SEC EDGAR company filings. Filing accessions and source URLs were retained during collection.

- [SEC EDGAR APIs](https://www.sec.gov/search-filings/edgar-application-programming-interfaces)
- [Accessing EDGAR Data](https://www.sec.gov/search-filings/edgar-search-assistance/accessing-edgar-data)