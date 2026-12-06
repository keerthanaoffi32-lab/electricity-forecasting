# Day-Ahead Electricity Demand Forecasting & Uncertainty Quantification

## Problem
Accurate day-ahead electricity demand forecasting is critical for grid stability, generation scheduling, and minimizing reserve costs. Point forecasts alone do not capture operational risk during peak hours, so this project pairs point forecasting with calibrated prediction intervals to quantify forecast uncertainty.

## Data
Hourly electricity demand time-series data (`forecast_results.csv`) covering September through December, including actual load (`actual`), model predictions (`forecast`), seasonal-naive benchmark predictions (`baseline`), absolute errors (`abs_error`), calendar features (`hour`, `weekday`, `month`), and static/adaptive prediction interval bounds.

## Method
A gradient-boosted decision tree model (**LightGBM**) was trained in Python (`forecast.py`) to generate day-ahead hourly demand forecasts using temporal and lag features, benchmarked against a seasonal-naive baseline. Both **static** and **adaptive conformal prediction** intervals were constructed at a 95% target coverage level, and the results were visualized in **Power BI** and **Tableau Public**.

## Results

| Metric | Value |
| :--- | :--- |
| **Model MAPE** | **3.50%** |
| **Adaptive Empirical Coverage (95% Target)** | **94.57%** |
| **Average Prediction Interval Width** | **172.86K** |

## Forecast Preview
![Forecast Plot](forecast_plot.png)

## Dashboards
* **Tableau Public (Live Interactive Dashboard):** [View Live Dashboard](https://public.tableau.com/views/ElectricityDemandForecast/Dashboard1)
  * Features an **Actual vs. Forecast** timeline, a **Weekday × Hour Error Heatmap**, and a **Model vs. Baseline** error comparison with synchronized monthly filtering.
* **Power BI Dashboard:** Included in this repository as `electricity_demand_forcast_dashboard.pbix` with DAX measures for MAPE, Coverage %, and Average Interval Width.

## How to Run
1. Clone the repository: `git clone https://github.com/keerthanaoffi32-lab/electricity-forecasting.git` and run `cd electricity-forecasting`
2. Install dependencies: `pip install pandas numpy lightgbm matplotlib scikit-learn`
3. Run the forecasting pipeline: `python forecast.py`
