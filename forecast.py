import numpy as np
import pandas as pd
import lightgbm as lgb
import matplotlib.pyplot as plt

# 1. Load: total demand across all clients, hourly
raw = pd.read_csv("LD2011_2014.txt", sep=";", decimal=",",
                  index_col=0, parse_dates=True)
y = raw.sum(axis=1).resample("h").sum()
y = y["2012-01-01":]
df = y.to_frame("demand")

# 2. Features (day-ahead style: only lags >= 24h)
df["lag_24"] = df["demand"].shift(24)
df["lag_48"] = df["demand"].shift(48)
df["lag_168"] = df["demand"].shift(168)
df["roll_mean_24"] = df["demand"].shift(24).rolling(24).mean()
df["hour"] = df.index.hour
df["dow"] = df.index.dayofweek
df["month"] = df.index.month
df = df.dropna()

feats = ["lag_24", "lag_48", "lag_168", "roll_mean_24", "hour", "dow", "month"]

# 3. Time-based split
train = df[:"2014-05-31"]
calib = df["2014-06-01":"2014-08-31"]
test = df["2014-09-01":]

# 4. Baseline: seasonal naive (same hour last week)
test_base = test["lag_168"]

# 5. LightGBM
model = lgb.LGBMRegressor(n_estimators=500, learning_rate=0.05,
                          num_leaves=31, random_state=42)
model.fit(train[feats], train["demand"])

calib_pred = model.predict(calib[feats])
test_pred = model.predict(test[feats])

# 6. Split conformal prediction (95%)
alpha = 0.05
scores = np.abs(calib["demand"].values - calib_pred)
n = len(scores)
q = np.quantile(scores, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n))
lower_s, upper_s = test_pred - q, test_pred + q

# 7. Adaptive version: rolling quantile of recent errors (30 days, lagged 24h)
all_part = pd.concat([calib, test])
all_pred = np.concatenate([calib_pred, test_pred])
abs_err = pd.Series(np.abs(all_part["demand"].values - all_pred),
                    index=all_part.index)
q_roll = abs_err.shift(24).rolling(24 * 30).quantile(1 - alpha)
q_roll = q_roll.reindex(test.index).fillna(q)

lower_a, upper_a = test_pred - q_roll.values, test_pred + q_roll.values

# 8. Metrics
def mape(a, f): return np.mean(np.abs((a - f) / a)) * 100
def coverage(a, lo, hi): return np.mean((a >= lo) & (a <= hi)) * 100

a = test["demand"].values
print(f"Baseline MAPE : {mape(a, test_base.values):.2f}%")
print(f"LightGBM MAPE : {mape(a, test_pred):.2f}%")
print(f"Static conformal coverage : {coverage(a, lower_s, upper_s):.1f}%, "
      f"avg width {np.mean(upper_s - lower_s):.0f}")
print(f"Adaptive conformal coverage: {coverage(a, lower_a, upper_a):.1f}%, "
      f"avg width {np.mean(upper_a - lower_a):.0f}")

# 9. Export for Power BI / Tableau
out = pd.DataFrame({
    "timestamp": test.index,
    "actual": a,
    "forecast": test_pred,
    "baseline": test_base.values,
    "lower_static": lower_s, "upper_static": upper_s,
    "lower_adaptive": lower_a, "upper_adaptive": upper_a,
})
out["abs_error"] = (out["actual"] - out["forecast"]).abs()
out["hour"] = out["timestamp"].dt.hour
out["weekday"] = out["timestamp"].dt.day_name()
out["month"] = out["timestamp"].dt.month_name()
out["covered_adaptive"] = ((out["actual"] >= out["lower_adaptive"]) &
                           (out["actual"] <= out["upper_adaptive"])).astype(int)
out.to_csv("forecast_results.csv", index=False)

# 10. Quick plot for the README
w = out.iloc[:24 * 7]
plt.figure(figsize=(12, 4))
plt.plot(w["timestamp"], w["actual"], label="Actual")
plt.plot(w["timestamp"], w["forecast"], label="Forecast")
plt.fill_between(w["timestamp"], w["lower_adaptive"], w["upper_adaptive"],
                 alpha=0.25, label="95% interval")
plt.legend(); plt.tight_layout(); plt.savefig("forecast_plot.png", dpi=150)