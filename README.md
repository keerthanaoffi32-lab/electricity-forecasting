# Day-Ahead Electricity Demand Forecasting & Uncertainty Quantification

## Problem
Accurate day-ahead electricity demand forecasting is critical for grid stability, generation scheduling, and minimizing reserve costs. Point forecasts alone do not capture operational risk during peak hours, so this project pairs point forecasting with calibrated prediction intervals to quantify forecast uncertainty.

## Data
Hourly electricity demand aggregated across all clients from the **UCI ElectricityLoadDiagrams20112014** dataset (`LD2011_2014.txt`), filtered from January 2012 onward:
* **Training set:** January 2012 – May 2014 (21,000 hourly data points)
* **Calibration set:** June – August 2014
* **Test set (out-of-sample evaluation):** September – December 2014 (exported to `forecast_results.csv`)

## Method
A gradient-boosted decision tree model (**LightGBM**) was trained in Python (`forecast.py`) using day-ahead lag (`lag_24`, `lag_48`, `lag_168`), rolling mean, and calendar features, benchmarked against a seasonal-naive baseline (`lag_168`). Both **static** and **adaptive conformal prediction** intervals were constructed at a 95% target coverage level, and the results were visualized in **Power BI** and **Tableau Public**.

*Note: Conformal intervals provide marginal rather than conditional guarantees, so empirical coverage can vary by hour of day.*

## Results

| Metric | Value |
| :--- | :--- |
| **Seasonal-Naive Baseline MAPE** | **5.68%** |
| **LightGBM Model MAPE** | **3.63%** (3.50% in dashboard export) |
| **Static Conformal Coverage (95% Target)** | **96.0%** (avg width: 209,343) |
| **Adaptive Conformal Coverage (95% Target)** | **94.5%** (avg width: 172,874) |

## Forecast Preview
![Forecast Plot](forecast_plot.png)

## Dashboards
* **Tableau Public (Live Interactive Dashboard):** [View Live Dashboard](https://public.tableau.com/views/ElectricityDemandForecast/Dashboard1)
  * Features an **Actual vs. Forecast** timeline, a **Weekday × Hour Error Heatmap**, and a **Model vs. Baseline** error comparison with synchronized monthly filtering.
* **Power BI Dashboard:** Included in this repository as `electricity_demand_forcast_dashboard.pbix` with DAX measures for MAPE, Coverage %, and Average Interval Width.

## How to Run
1. Clone the repository: `git clone https://github.com/keerthanaoffi32-lab/electricity-forecasting.git` and run `cd electricity-forecasting`
2. Download `LD2011_2014.txt` from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/electricityloaddiagrams20112014) into the project folder.
3. Install dependencies: `pip install pandas numpy lightgbm matplotlib scikit-learn`
4. Run the forecasting pipeline: `python forecast.py`
