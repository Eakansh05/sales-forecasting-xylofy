# Intelligent Sales Forecasting System

**Author:** Eakansh Kshirsagar  
**Project:** XYlofy Internship — Week 3 & 4 Final Project  
**Date:** July 2026  

---

## Project Overview

For my final project at the XYlofy Internship, I built an end-to-end sales forecasting and inventory optimization system. The goal of this project is to analyze historical sales data, forecast future demand across different business segments, detect sales anomalies, and cluster products to recommend stocking strategies.

I implemented three time series forecasting models: **SARIMA**, **Facebook Prophet**, and **XGBoost**, comparing their performance using MAE, RMSE, and MAPE. I also developed weekly anomaly detection using Isolation Forest and local Z-Scores, and segmented product demand using K-Means clustering. Finally, I built an interactive Streamlit dashboard to let business stakeholders explore these insights in real-time.

---

## Datasets Used

### 1. Primary Dataset: Superstore Sales
- **File:** `train.csv`
- **Rows/Columns:** 9,800 rows × 18 columns
- **Timeframe:** January 2015 – December 2018 (4 years)
- **Target Variable:** `Sales` (revenue per transaction)
- **Features:** Order Date, Ship Date, Category, Sub-Category, Region, Segment, and Product ID

### 2. Supplementary Dataset: Video Game Sales
- **File:** `vgsales.csv`
- **Purpose:** Used to practice merging and analyzing multi-source data across overlapping time ranges (by year).

---

## Tasks & Methodology

### Task 1: Data Ingestion & Exploratory Data Analysis
- I loaded the primary dataset, parsed dates, and extracted time features (Year, Month, Quarter, Season).
- I resampled the transaction-level data to create `weekly_sales.csv` and `monthly_sales.csv`.
- I merged the Superstore yearly sales with the physical Video Game sales dataset, finding that physical video game sales declined sharply due to digital distribution shifts, while Superstore sales grew steadily.
- I answered four key business questions:
  1. *Top Revenue Category*: Technology generates the highest sales ($836,154+).
  2. *Regional Growth*: The West region shows the most consistent year-on-year sales growth.
  3. *Order-to-Ship Time*: The average shipping delay is 3.96 days, with very low variance between regions.
  4. *Sales Spikes*: November and December consistently show a 40-50% surge in monthly sales.

### Task 2: Time Series Decomposition & Stationarity
- I ran additive decomposition on the monthly sales, identifying a clear upward trend and strong yearly seasonality.
- I used the Augmented Dickey-Fuller (ADF) test to evaluate stationarity. Because the series was non-stationary, I applied first-order differencing to stabilize the mean.

### Task 3: Sales Forecasting
I split the monthly sales dataset chronologically (45 months for training, last 3 months for testing/validation) and built three forecasting models:
1. **SARIMA**: I tuned parameters using `pmdarima` (Auto-ARIMA) and made a 3-month forecast with 95% confidence intervals.
2. **Facebook Prophet**: I fitted a Prophet model with yearly seasonality.
3. **XGBoost**: I engineered time-lag features (Lags 1-3) and rolling means to forecast sales.

*Evaluation*: SARIMA achieved the lowest error on overall sales (MAPE of 20.36%), followed by XGBoost (20.50%) and Prophet (21.89%).

### Task 4: Segment-Level Forecasting
- I applied Prophet to forecast sales for five key segments: the West and East regions, and the Furniture, Technology, and Office Supplies categories.
- Prophet was selected for segment forecasts because it robustly handles seasonal features and noisy sub-segments without manual configuration.

### Task 5: Anomaly Detection
- I implemented two anomaly detection approaches on weekly sales data:
  1. **Isolation Forest**: Flagged 11 anomalous weeks globally.
  2. **Z-Score (±2σ)**: Flagged local weekly sales anomalies against a rolling mean.
- Cross-checking the anomalies showed they cluster around Black Friday (week 47) and the December holiday shopping rush (week 50), which represent expected seasonal surges.

### Task 6: Product Demand Segmentation
- I aggregated sales at the sub-category level and ran K-Means clustering on volume, order value, growth rate, and sales volatility.
- Using the Elbow Method, I set the optimal number of clusters to 4 and mapped them to demand labels:
  - *High Volume, Stable Demand* (e.g. Chairs, Phones)
  - *Growing Demand* (e.g. Copiers, Accessories)
  - *High Volatility* (e.g. Tables, Machines)
  - *Low Volume, Niche* (e.g. Fasteners, Envelopes)
- I provided tailored stocking and safety stock strategies for each cluster.

### Task 7: Streamlit Dashboard
- I developed a multi-page Streamlit dashboard to visualize the findings.
- The dashboard is clean, styled with a cohesive indigo-slate color theme, and renders responsive charts using Plotly.

### Task 8: Business Report
- I generated a Microsoft Word executive summary (`summary.docx`) containing the final metrics, analysis, and recommendations for stakeholders.

---

## Project Structure

```text
SalesForecasting_Eakansh Kshirsagar/
├── analysis.ipynb          # Jupyter Notebook containing Tasks 1–8
├── app.py                  # Streamlit dashboard script
├── train.csv               # Primary Superstore dataset
├── vgsales.csv             # Video Game dataset
├── requirements.txt        # Python package dependencies
├── summary.docx            # Executive report (generated)
├── run_notebook.py         # Helper script to run the notebook
├── .gitignore              # Files to ignore in git commits
├── model_metrics.csv       # Comparison table metrics (generated)
├── anomaly_data.csv        # Outlier detection results (generated)
├── cluster_data.csv        # K-Means clustering results (generated)
├── monthly_sales.csv       # Monthly aggregated sales (generated)
├── weekly_sales.csv        # Weekly aggregated sales (generated)
└── charts/                 # Saved PNG charts from notebook (generated)
```

---

## Running the Project Locally

### 1. Set Up Environment & Install Packages
```bash
# Create virtual environment
python -m venv .venv

# Activate virtual environment (Windows)
.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Run the Notebook
To regenerate all plots, data tables, and `summary.docx`, run:
```bash
python run_notebook.py
```

### 3. Launch the Streamlit Dashboard
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser to view the interactive dashboard.
