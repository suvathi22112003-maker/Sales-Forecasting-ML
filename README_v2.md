# 🚀 SalesCast AI Pro — Advanced Sales Forecast System

> Production-grade ML forecasting dashboard with dark theme, anomaly detection, what-if analysis, and ensemble models.

---

## 🔥 What's New in v2.0

| Feature | v1 | v2 Pro |
|---|---|---|
| ML Models | 9 | **15+** (incl. LightGBM, ElasticNet, MLP, Extra Trees, Stacking) |
| Feature Engineering | Basic | **50+ features** (lags, rolling, fourier, rate-of-change) |
| UI Theme | Light gradient | **Dark cyberpunk theme** |
| Anomaly Detection | ❌ | ✅ Z-Score, IQR, Rolling — multi-method |
| What-If Simulation | ❌ | ✅ Feature sensitivity + 3-scenario |
| Time-Series CV | ❌ | ✅ TimeSeriesSplit with box plots |
| Seasonal Decompose | ❌ | ✅ Multiplicative decomposition |
| ACF / PACF | ❌ | ✅ Autocorrelation analysis |
| Confidence Interval | ❌ | ✅ Bootstrap-based CI band |
| Stacking Ensemble | ❌ | ✅ Auto StackingRegressor |
| Export Formats | CSV | **CSV + JSON + Text Report** |
| Forecast Rollup | ❌ | ✅ Weekly + Monthly aggregation |
| Data Quality Score | ❌ | ✅ Scored dashboard |

---

## 🚀 Quick Start

```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## 📁 Project Structure

```
sales_forecast_v2/
├── app.py              ← Full Streamlit application (~700 lines)
├── requirements.txt    ← All Python dependencies
└── README.md           ← This file
```

---

## 🗂️ 8-Tab Dashboard

| Tab | What it does |
|---|---|
| 📋 Data Hub | Data preview, quality score, distribution plots |
| 📊 Deep EDA | Trend+smoothing, heatmap, decomposition, ACF/PACF, correlation |
| 🔴 Anomaly Detect | Z-Score / IQR / Rolling window — multi-method comparison |
| 🤖 ML Training | 15+ models, time-series CV, radar chart, feature importance |
| 📉 Evaluation | Residuals, Q-Q plot, error over time, all-model comparison |
| 🔮 Forecast | Rolling forecast + CI bands, weekly/monthly rollup |
| 🧪 What-If | Scenario simulation, sensitivity analysis, 3-scenario forecast |
| 📤 Export | CSV / JSON / Text report download |

---

## 🤖 Models

- Linear, Ridge, Lasso, ElasticNet, Bayesian Ridge
- Decision Tree, Random Forest, Extra Trees
- Gradient Boosting, AdaBoost, XGBoost, LightGBM
- SVR, KNN, MLP Neural Network
- **⭐ Auto Stacking Ensemble**

---

## 📐 Feature Engineering (50+ features)

- Date parts: Year, Month, Day, DOW, Quarter, WOY, DOY
- Cyclic encoding: Sin/Cos Month, Sin/Cos DOW
- Calendar flags: IsWeekend, IsMonthEnd, IsMonthStart, IsQuarterEnd
- Lag features: 1, 2, 3, 7, 14, 21, 28, 30, 60, 90 days
- Rolling stats: Mean, Std, Max, Min, Median @ 3/7/14/30/60/90 windows
- Rate of change: DoD, WoW, MoM
- Expanding: cumulative mean and std

---

## 📦 Requirements

- Python 3.9+
- Core: streamlit, pandas, numpy, scipy
- ML: scikit-learn, xgboost, lightgbm
- Stats: statsmodels
- Viz: plotly, matplotlib, seaborn

---

*Built with 🔥 for advanced ML Sales Forecasting*
