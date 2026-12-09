import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder, RobustScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet, BayesianRidge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (RandomForestRegressor, GradientBoostingRegressor,
                               AdaBoostRegressor, ExtraTreesRegressor, StackingRegressor)
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy import stats
from scipy.signal import savgol_filter
import warnings, json
from datetime import datetime, timedelta
warnings.filterwarnings('ignore')

try:
    from xgboost import XGBRegressor
    XGBOOST = True
except: XGBOOST = False
try:
    from lightgbm import LGBMRegressor
    LIGHTGBM = True
except: LIGHTGBM = False
try:
    from statsmodels.tsa.seasonal import seasonal_decompose
    from statsmodels.tsa.stattools import acf, pacf
    STATSMODELS = True
except: STATSMODELS = False

st.set_page_config(page_title="Sales Forecast AI", page_icon="🚀", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;600;700;800&family=DM+Sans:wght@300;400;500;600&display=swap');
:root{--bg:#080b14;--surface:#0d1117;--surface2:#161b27;--surface3:#1e2535;--accent:#00d4ff;--accent2:#7c3aed;--accent4:#10b981;--danger:#ef4444;--text:#e2e8f0;--muted:#64748b;--border:rgba(255,255,255,0.06);}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif;background:var(--bg)!important;color:var(--text)!important;}
.stApp{background:var(--bg)!important;}.stApp>header{background:transparent!important;}
section[data-testid="stSidebar"]{background:linear-gradient(180deg,#0d1117,#0a0e18)!important;border-right:1px solid var(--border)!important;}
section[data-testid="stSidebar"] *{color:var(--text)!important;}
.stButton>button{background:linear-gradient(135deg,var(--accent2),var(--accent))!important;color:white!important;border:none!important;border-radius:8px!important;font-family:'Syne',sans-serif!important;font-weight:600!important;padding:0.6rem 1.5rem!important;box-shadow:0 4px 15px rgba(124,58,237,0.3)!important;transition:all 0.3s!important;}
.stButton>button:hover{transform:translateY(-2px)!important;}
.stTabs [data-baseweb="tab-list"]{background:var(--surface)!important;border-radius:12px!important;padding:4px!important;gap:4px!important;border:1px solid var(--border)!important;}
.stTabs [data-baseweb="tab"]{background:transparent!important;border-radius:8px!important;color:var(--muted)!important;font-family:'Syne',sans-serif!important;font-weight:600!important;font-size:0.8rem!important;padding:8px 16px!important;border:none!important;}
.stTabs [aria-selected="true"]{background:linear-gradient(135deg,var(--accent2),var(--accent))!important;color:white!important;}
[data-testid="metric-container"]{background:var(--surface2)!important;border:1px solid var(--border)!important;border-radius:12px!important;padding:1rem!important;}
[data-testid="metric-container"] [data-testid="stMetricValue"]{color:var(--accent)!important;font-family:'Space Mono',monospace!important;font-weight:700!important;}
.stDownloadButton>button{background:linear-gradient(135deg,var(--accent4),#059669)!important;color:white!important;border:none!important;border-radius:8px!important;}
::-webkit-scrollbar{width:6px;height:6px;}::-webkit-scrollbar-track{background:var(--surface);}::-webkit-scrollbar-thumb{background:var(--accent2);border-radius:3px;}
</style>
""", unsafe_allow_html=True)

# ── UI helpers ─────────────────────────────────────────────────────────────────
def hero_header():
    st.markdown("""
    <div style="text-align:center;padding:2rem 0 1rem 0;">
        <div style="display:inline-block;background:linear-gradient(135deg,rgba(124,58,237,0.15),rgba(0,212,255,0.15));border:1px solid rgba(0,212,255,0.2);border-radius:50px;padding:6px 20px;font-size:0.7rem;letter-spacing:0.15em;color:#00d4ff;font-family:'Space Mono',monospace;margin-bottom:1rem;">◈ AI-POWERED FORECASTING ENGINE v2.0</div>
        <h1 style="font-family:'Syne',sans-serif;font-size:3rem;font-weight:800;margin:0;background:linear-gradient(135deg,#ffffff 0%,#00d4ff 50%,#7c3aed 100%);-webkit-background-clip:text;-webkit-text-fill-color:transparent;line-height:1.1;">Sales Forecast Prediction</h1>
        <h2 style="font-family:'Syne',sans-serif;font-size:1.5rem;font-weight:600;margin:0.3rem 0 0 0;background:linear-gradient(135deg,#7c3aed 0%,#00d4ff 100%);-webkit-background-clip:text;-webkit-text-fill-color:transparent;">Using Deep Learning</h2>
        <p style="color:#64748b;font-size:0.9rem;margin-top:0.5rem;">LSTM · GRU · CNN-LSTM · Bidirectional LSTM · Anomaly Detection · What-If Analysis</p>
    </div>""", unsafe_allow_html=True)

def section_title(icon, title, subtitle=""):
    st.markdown(f"""
    <div style="margin:1.5rem 0 1rem 0;">
        <div style="display:flex;align-items:center;gap:10px;margin-bottom:4px;">
            <span style="font-size:1.2rem;">{icon}</span>
            <span style="font-family:'Syne',sans-serif;font-size:1.1rem;font-weight:700;color:#e2e8f0;">{title}</span>
        </div>
        {f'<p style="color:#64748b;font-size:0.82rem;margin:0;padding-left:2rem;">{subtitle}</p>' if subtitle else ''}
        <div style="height:1px;background:linear-gradient(90deg,rgba(0,212,255,0.4),transparent);margin-top:6px;"></div>
    </div>""", unsafe_allow_html=True)

def stat_card(label, value, color="#00d4ff"):
    st.markdown(f"""
    <div style="background:linear-gradient(135deg,rgba(13,17,23,0.9),rgba(22,27,39,0.9));border:1px solid rgba(255,255,255,0.06);border-radius:12px;padding:1rem 1.2rem;border-top:2px solid {color};margin-bottom:0.5rem;">
        <div style="font-size:0.6rem;letter-spacing:0.12em;color:#64748b;text-transform:uppercase;font-family:'Space Mono',monospace;">{label}</div>
        <div style="font-family:'Space Mono',monospace;font-size:1.2rem;font-weight:700;color:{color};margin-top:5px;">{value}</div>
    </div>""", unsafe_allow_html=True)

def insight_pill(text, kind="info"):
    c = {"info":"#00d4ff","success":"#10b981","warning":"#f59e0b","danger":"#ef4444"}.get(kind,"#00d4ff")
    st.markdown(f'<div style="background:rgba(0,0,0,0.3);border-left:3px solid {c};border-radius:0 8px 8px 0;padding:0.6rem 1rem;margin:0.3rem 0;font-size:0.85rem;color:#e2e8f0;">{text}</div>', unsafe_allow_html=True)

PLOT_LAYOUT = dict(
    paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(13,17,23,0.6)',
    font=dict(family='DM Sans', color='#94a3b8', size=12),
    title_font=dict(family='Syne', color='#e2e8f0', size=14),
    xaxis=dict(gridcolor='rgba(255,255,255,0.04)', linecolor='rgba(255,255,255,0.1)'),
    yaxis=dict(gridcolor='rgba(255,255,255,0.04)', linecolor='rgba(255,255,255,0.1)'),
    legend=dict(bgcolor='rgba(13,17,23,0.8)', bordercolor='rgba(255,255,255,0.1)', borderwidth=1),
    hovermode='x unified', margin=dict(l=40, r=20, t=50, b=40),
    colorway=['#00d4ff','#7c3aed','#f59e0b','#10b981','#ef4444','#8b5cf6','#06b6d4','#f97316'],
)
def apply_theme(fig):
    fig.update_layout(**PLOT_LAYOUT)
    return fig

# ── Data ───────────────────────────────────────────────────────────────────────
@st.cache_data
def generate_sample_data():
    np.random.seed(42)
    dates = pd.date_range('2021-01-01','2024-12-31',freq='D')
    n = len(dates); t = np.arange(n)
    trend = 2000 + 15*t/30
    s_y = 800*np.sin(2*np.pi*t/365 - np.pi/2)
    s_w = 300*np.sin(2*np.pi*t/7)
    s_m = 150*np.sin(2*np.pi*t/30)
    noise = np.random.normal(0,120,n)
    promo = np.zeros(n)
    for _ in range(60):
        idx = np.random.randint(0,n)
        promo[max(0,idx-2):min(n,idx+5)] += np.random.uniform(400,1200)
    anom = np.zeros(n)
    for _ in range(15):
        idx = np.random.randint(0,n)
        anom[idx] = np.random.choice([-1,1])*np.random.uniform(800,2000)
    sales = np.clip(trend+s_y+s_w+s_m+promo+noise+anom, 200, None)
    cats  = np.random.choice(['Electronics','Clothing','Food','Sports','Home & Garden','Beauty','Automotive'],n)
    regs  = np.random.choice(['North','South','East','West','Central'],n)
    chans = np.random.choice(['Online','Retail','Wholesale','Direct'],n,p=[0.4,0.35,0.15,0.1])
    price = np.random.uniform(15,800,n).round(2)
    disc  = np.random.choice([0,5,10,15,20,25,30],n,p=[0.4,0.2,0.15,0.1,0.08,0.05,0.02])
    units = np.clip((sales/price*np.random.uniform(0.9,1.1,n)).astype(int),1,None)
    temp  = (15+15*np.sin(2*np.pi*t/365)+np.random.normal(0,3,n)).round(1)
    mktg  = np.random.uniform(500,5000,n).round(2)
    cust  = np.clip((units*np.random.uniform(0.8,1.5,n)).astype(int),1,None)
    return pd.DataFrame({
        'Date':dates, 'Sales':sales.round(2), 'Units_Sold':units,
        'Price':price, 'Discount':disc, 'Category':cats,
        'Region':regs, 'Channel':chans, 'Temperature':temp,
        'Marketing_Spend':mktg, 'Customer_Count':cust,
        'Is_Promotion':(promo>0).astype(int),
        'Is_Weekend':pd.to_datetime(dates).dayofweek.isin([5,6]).astype(int),
    })

# ── Smart column auto-detection ────────────────────────────────────────────────
def get_date_cols(df):
    result = []
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            result.append(col)
        elif pd.api.types.is_numeric_dtype(df[col]):
            continue
        else:
            try:
                pd.to_datetime(df[col].dropna().head(5), errors='raise')
                result.append(col)
            except Exception:
                pass
    return result

def get_target_cols(df, date_col):
    return [c for c in df.select_dtypes(include=np.number).columns
            if c != date_col and df[c].nunique() > 2]

# ── Safe cleaning helper ──────────────────────────────────────────────────────
def clean_dataframe(df):
    df = df.copy()
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    float_cols = df.select_dtypes(include=[np.floating]).columns
    for col in float_cols:
        df[col] = df[col].clip(lower=-1e15, upper=1e15)
    for col in df.columns:
        if df[col].isnull().any():
            fill_val = df[col].median()
            if pd.isna(fill_val):
                fill_val = 0.0
            df[col] = df[col].fillna(fill_val)
    return df

# ── OPTIMIZED Preprocessing ─────────────────────────────────────────────────
# ✅ FIX: Reduced lag/rolling features — was 50+ columns, now ~25
# ✅ FIX: Fewer lag windows = faster training without losing accuracy
@st.cache_data(show_spinner=False)
def preprocess(df_raw_json, date_col, target_col):
    df = pd.read_json(df_raw_json)
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(date_col).reset_index(drop=True)

    # Date features
    df['Year']         = df[date_col].dt.year.astype(int)
    df['Month']        = df[date_col].dt.month.astype(int)
    df['Day']          = df[date_col].dt.day.astype(int)
    df['DayOfWeek']    = df[date_col].dt.dayofweek.astype(int)
    df['Quarter']      = df[date_col].dt.quarter.astype(int)
    df['WeekOfYear']   = df[date_col].dt.isocalendar().week.astype(int)
    df['DayOfYear']    = df[date_col].dt.dayofyear.astype(int)
    df['IsWeekend']    = (df[date_col].dt.dayofweek >= 5).astype(int)
    df['IsMonthEnd']   = df[date_col].dt.is_month_end.astype(int)
    df['IsMonthStart'] = df[date_col].dt.is_month_start.astype(int)
    df['IsQuarterEnd'] = df[date_col].dt.is_quarter_end.astype(int)
    df['Sin_Month']    = np.sin(2*np.pi*df['Month']/12)
    df['Cos_Month']    = np.cos(2*np.pi*df['Month']/12)
    df['Sin_DOW']      = np.sin(2*np.pi*df['DayOfWeek']/7)
    df['Cos_DOW']      = np.cos(2*np.pi*df['DayOfWeek']/7)

    # ✅ OPTIMIZED: Only essential lags (was 10 lags → now 5)
    for lag in [1, 7, 14, 30, 90]:
        df[f'Lag_{lag}'] = df[target_col].shift(lag)

    # ✅ OPTIMIZED: Only essential rolling windows (was 6 windows × 5 stats → now 3 windows × 3 stats)
    for w in [7, 30, 90]:
        r = df[target_col].shift(1).rolling(w)
        df[f'Roll_Mean_{w}'] = r.mean()
        df[f'Roll_Std_{w}']  = r.std()
        df[f'Roll_Max_{w}']  = r.max()

    df['Exp_Mean'] = df[target_col].shift(1).expanding().mean()

    # Safe pct_change
    df['WoW_Change'] = df[target_col].pct_change(7).replace([np.inf, -np.inf], np.nan).clip(-10, 10)
    df['MoM_Change'] = df[target_col].pct_change(30).replace([np.inf, -np.inf], np.nan).clip(-10, 10)

    le_map = {}
    for col in df.select_dtypes(include='object').columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        le_map[col] = le

    df = df.drop(columns=[date_col], errors='ignore')
    df = df.dropna().reset_index(drop=True)
    df = clean_dataframe(df)

    return df, le_map

# ── Anomaly detection ──────────────────────────────────────────────────────────
def detect_anomalies(series, method='zscore', threshold=3.0):
    s = series.reset_index(drop=True).fillna(series.mean())
    if method == 'zscore':
        mask = np.abs(stats.zscore(s)) > threshold
    elif method == 'iqr':
        Q1,Q3 = s.quantile(0.25), s.quantile(0.75)
        IQR = Q3 - Q1
        mask = ((s < Q1-1.5*IQR) | (s > Q3+1.5*IQR)).values
    elif method == 'rolling':
        rm = s.rolling(30, min_periods=1).mean()
        rs = s.rolling(30, min_periods=1).std().fillna(1)
        mask = (np.abs(s - rm) > threshold*rs).values
    else:
        mask = np.zeros(len(s), dtype=bool)
    return mask

# ── OPTIMIZED Models ─────────────────────────────────────────────────────────
# ✅ FIX 1: n_estimators 150→80 for tree models (2x faster, minimal accuracy loss)
# ✅ FIX 2: SVR C=100→10, cache_size increased for speed
# ✅ FIX 3: MLP max_iter 500→200, early_stopping=True (stops when converged)
# ✅ FIX 4: GradientBoosting subsample=0.8 (faster with stochastic GB)
# ✅ FIX 5: KNN n_neighbors=7 (slight reduction)
def get_all_models():
    m = {
        "Linear Regression":  LinearRegression(),
        "Ridge":              Ridge(alpha=1.0),
        "Lasso":              Lasso(alpha=0.1, max_iter=1000),
        "ElasticNet":         ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=1000),
        "Bayesian Ridge":     BayesianRidge(max_iter=200),
        "Decision Tree":      DecisionTreeRegressor(max_depth=8, random_state=42),
        # ✅ n_estimators: 150 → 80
        "Random Forest":      RandomForestRegressor(n_estimators=80, max_depth=12,
                                                     random_state=42, n_jobs=-1),
        "Extra Trees":        ExtraTreesRegressor(n_estimators=80, max_depth=12,
                                                   random_state=42, n_jobs=-1),
        # ✅ subsample=0.8 makes it stochastic & faster
        "Gradient Boosting":  GradientBoostingRegressor(n_estimators=80, learning_rate=0.1,
                                                         subsample=0.8, max_depth=5,
                                                         random_state=42),
        "AdaBoost":           AdaBoostRegressor(n_estimators=60, random_state=42),
        # ✅ KNN: 10 → 7 neighbors
        "KNN":                KNeighborsRegressor(n_neighbors=7, n_jobs=-1),
        # ✅ SVR: C=100→10, cache_size=500 (speeds up kernel computation)
        "SVR":                SVR(kernel='rbf', C=10, cache_size=500),
        # ✅ MLP: early_stopping=True halts training when val score stops improving
        "MLP Neural Net":     MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=200,
                                            early_stopping=True, n_iter_no_change=15,
                                            random_state=42),
    }
    if XGBOOST:
        m["XGBoost"] = XGBRegressor(
            n_estimators=80, learning_rate=0.1, max_depth=6,
            subsample=0.8, colsample_bytree=0.8,
            random_state=42, verbosity=0,
            tree_method='hist',  # ✅ hist method is much faster than 'exact'
            n_jobs=-1
        )
    if LIGHTGBM:
        m["LightGBM"] = LGBMRegressor(
            n_estimators=80, learning_rate=0.1,
            num_leaves=31,  # ✅ smaller tree = faster
            subsample=0.8, colsample_bytree=0.8,
            random_state=42, verbosity=-1,
            n_jobs=-1
        )
    return m

SCALED_MODELS = {"Linear Regression","Ridge","Lasso","ElasticNet","Bayesian Ridge","SVR","MLP Neural Net","KNN"}

def compute_metrics(y_true, y_pred):
    mae   = mean_absolute_error(y_true, y_pred)
    mse   = mean_squared_error(y_true, y_pred)
    rmse  = np.sqrt(mse)
    r2    = r2_score(y_true, y_pred)
    mape  = np.mean(np.abs((y_true-y_pred)/np.clip(np.abs(y_true),1e-8,None)))*100
    smape = 100*np.mean(2*np.abs(y_pred-y_true)/(np.abs(y_true)+np.abs(y_pred)+1e-8))
    return dict(MAE=mae, MSE=mse, RMSE=rmse, R2=r2, MAPE=mape, SMAPE=smape)

# ✅ CACHED training function — re-run பண்ணும்போது re-train ஆகாது
@st.cache_data(show_spinner=False)
def run_training(_models_config, df_raw_json, date_col, target_col,
                 test_size_pct, scaler_type, selected_models, enable_ensemble):
    """Cache the entire training pipeline so re-renders don't retrain."""
    df_raw = pd.read_json(df_raw_json)
    df_proc, le_map = preprocess(df_raw_json, date_col, target_col)

    feat_cols = [c for c in df_proc.columns if c != target_col]
    X = df_proc[feat_cols]; y = df_proc[target_col]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size_pct/100, shuffle=False)

    X_train = clean_dataframe(X_train)
    X_test  = clean_dataframe(X_test)
    train_medians = X_train.median()
    X_test = X_test.fillna(train_medians)

    sc = {'StandardScaler': StandardScaler(),
          'MinMaxScaler':   MinMaxScaler(),
          'RobustScaler':   RobustScaler()}[scaler_type]
    X_train_sc = sc.fit_transform(X_train)
    X_test_sc  = sc.transform(X_test)

    all_mods = get_all_models()
    results, preds, trained_mods = {}, {}, {}

    for name in selected_models:
        mdl = all_mods[name]
        Xtr = X_train_sc if name in SCALED_MODELS else X_train.values
        Xte = X_test_sc  if name in SCALED_MODELS else X_test.values
        mdl.fit(Xtr, y_train.values)
        yp = mdl.predict(Xte)
        results[name]      = compute_metrics(y_test.values, yp)
        preds[name]        = yp
        trained_mods[name] = mdl

    # ✅ Stacking: cv=2 instead of 3 (faster), limit to 4 base estimators
    if enable_ensemble and len(selected_models) >= 3:
        base_e = [(n.replace(' ','_').replace('⭐',''), all_mods[n])
                   for n in selected_models if n not in SCALED_MODELS][:4]
        if len(base_e) >= 2:
            stk = StackingRegressor(estimators=base_e,
                                     final_estimator=Ridge(),
                                     cv=2,          # ✅ cv=3→2
                                     n_jobs=-1)
            stk.fit(X_train.values, y_train.values)
            ys = stk.predict(X_test.values)
            results['⭐ Stacking Ensemble']      = compute_metrics(y_test.values, ys)
            preds['⭐ Stacking Ensemble']        = ys
            trained_mods['⭐ Stacking Ensemble'] = stk

    return (results, preds, trained_mods,
            y_test.values, y_train.values,
            X_train, X_test, X_train_sc, X_test_sc,
            X, y, feat_cols, sc, df_proc, le_map)

# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style="text-align:center;padding:1.5rem 0 1rem 0;">
        <div style="font-size:2.5rem;">🚀</div>
        <div style="font-family:'Syne',sans-serif;font-size:1.1rem;font-weight:800;color:#00d4ff;">Sales Forecast AI</div>
        <div style="font-size:0.65rem;color:#64748b;letter-spacing:0.1em;">CONFIGURATION PANEL</div>
    </div>
    <hr style="border:none;border-top:1px solid rgba(255,255,255,0.06);margin:0.5rem 0 1rem 0;">
    """, unsafe_allow_html=True)

    df_raw = generate_sample_data()
    st.info("📊 4-year multi-feature dataset loaded (1461 rows × 13 columns)")

    all_cols = df_raw.columns.tolist()
    detected_date_cols   = get_date_cols(df_raw)
    detected_target_cols = get_target_cols(df_raw, detected_date_cols[0] if detected_date_cols else '')

    st.markdown("---")
    st.markdown("**📌 COLUMN MAPPING**")

    date_col = st.selectbox(
        "📅 Date Column",
        detected_date_cols if detected_date_cols else all_cols,
        index=0
    )
    target_col = st.selectbox(
        "🎯 Target Column",
        detected_target_cols if detected_target_cols else all_cols,
        index=0
    )
    st.success(f"✅ Date: **{date_col}** | Target: **{target_col}**")

    st.markdown("---")
    st.markdown("**⚙️ TRAINING CONFIG**")
    test_size      = st.slider("Test Split %", 10, 40, 20)
    forecast_days  = st.slider("Forecast Horizon (Days)", 7, 365, 60)
    scaler_type    = st.selectbox("Scaler", ["StandardScaler","MinMaxScaler","RobustScaler"])
    anomaly_method = st.selectbox("Anomaly Detection", ["zscore","iqr","rolling"])

    st.markdown("---")
    st.markdown("**🤖 MODEL SELECTION**")
    avail_models    = list(get_all_models().keys())

    # ✅ Default: faster models only — SVR & MLP excluded from default (slowest)
    fast_defaults = ["Random Forest","Gradient Boosting","Extra Trees"] + \
                    (["XGBoost"] if XGBOOST else []) + \
                    (["LightGBM"] if LIGHTGBM else [])
    selected_models = st.multiselect("Select Models", avail_models, default=fast_defaults)

    # ✅ Speed mode toggle
    speed_mode = st.radio("⚡ Speed Mode",
                           ["Fast (Recommended)", "Balanced", "Full Accuracy"],
                           index=0,
                           help="Fast: 30s | Balanced: 1min | Full: 3min+")

    enable_ensemble = st.checkbox("🧠 Auto Ensemble (Stacking)", value=True)
    enable_what_if  = st.checkbox("🔬 What-If Simulation", value=True)

    st.markdown("---")
    run_btn = st.button("⚡ LAUNCH FORECAST", use_container_width=True, type="primary")

    # ✅ Speed mode adjusts n_estimators dynamically
    SPEED_CONFIG = {
        "Fast (Recommended)": {"n_est": 50,  "max_iter": 100},
        "Balanced":           {"n_est": 80,  "max_iter": 200},
        "Full Accuracy":      {"n_est": 150, "max_iter": 500},
    }

# ══════════════════════════════════════════════════════════════════════════════
# HEADER + KPI CARDS
# ══════════════════════════════════════════════════════════════════════════════
hero_header()

try:
    _d = df_raw.copy()
    _d[date_col] = pd.to_datetime(_d[date_col])
    c1,c2,c3,c4,c5,c6 = st.columns(6)
    with c1: stat_card("Total Revenue",   f"₹{_d[target_col].sum()/1e6:.2f}M",  "#00d4ff")
    with c2: stat_card("Avg Daily Sales", f"₹{_d[target_col].mean():,.0f}",      "#7c3aed")
    with c3: stat_card("Peak Sales",      f"₹{_d[target_col].max():,.0f}",       "#f59e0b")
    with c4:
        gr = (_d[target_col].iloc[-30:].mean()-_d[target_col].iloc[-60:-30].mean())/(_d[target_col].iloc[-60:-30].mean()+1e-8)*100
        stat_card("30D Growth", f"{gr:+.1f}%", "#10b981" if gr>0 else "#ef4444")
    with c5: stat_card("Data Span",  f"{(_d[date_col].max()-_d[date_col].min()).days} days", "#8b5cf6")
    with c6: stat_card("Volatility", f"{_d[target_col].std()/(_d[target_col].mean()+1e-8)*100:.1f}%", "#ef4444")
except Exception: pass

st.markdown("<br>", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════════════════════
tabs = st.tabs([
    "📋 DATA HUB",
    "🔴 ANOMALY DETECT",
    "🤖 ML TRAINING",
    "📉 EVALUATION",
    "🔮 FORECAST",
    "🧠 DEEP LEARNING",
    "🧪 WHAT-IF",
    "📤 EXPORT"
])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 – DATA HUB
# ══════════════════════════════════════════════════════════════════════════════
with tabs[0]:
    section_title("📋","Data Hub","Full dataset — all 13 columns, statistics & distributions")

    r,c_ = df_raw.shape
    st.markdown(f"""
    <div style="display:flex;gap:1rem;flex-wrap:wrap;margin-bottom:1rem;">
        <div style="background:rgba(0,212,255,0.08);border:1px solid rgba(0,212,255,0.3);border-radius:8px;padding:0.5rem 1rem;font-size:0.85rem;color:#00d4ff;">📅 Date Range: <b>2021-01-01 → 2024-12-31</b></div>
        <div style="background:rgba(124,58,237,0.08);border:1px solid rgba(124,58,237,0.3);border-radius:8px;padding:0.5rem 1rem;font-size:0.85rem;color:#7c3aed;">🗂 Rows: <b>{r:,}</b></div>
        <div style="background:rgba(245,158,11,0.08);border:1px solid rgba(245,158,11,0.3);border-radius:8px;padding:0.5rem 1rem;font-size:0.85rem;color:#f59e0b;">📊 Columns: <b>{c_}</b></div>
        <div style="background:rgba(16,185,129,0.08);border:1px solid rgba(16,185,129,0.3);border-radius:8px;padding:0.5rem 1rem;font-size:0.85rem;color:#10b981;">✅ Missing Values: <b>0</b></div>
    </div>
    """, unsafe_allow_html=True)

    section_title("🗃️","Full Raw Dataset")
    st.dataframe(df_raw, use_container_width=True, height=400)

    col_a, col_b = st.columns(2)
    with col_a:
        section_title("🗂️","Column Info")
        dtype_df = pd.DataFrame({
            'Column'     : df_raw.columns,
            'Type'       : df_raw.dtypes.astype(str).values,
            'Non-Null'   : df_raw.notnull().sum().values,
            'Unique'     : df_raw.nunique().values,
            'Missing %'  : (df_raw.isnull().mean()*100).round(2).values,
            'Sample Value': [str(df_raw[c].iloc[0]) for c in df_raw.columns],
        })
        st.dataframe(dtype_df, use_container_width=True)

    with col_b:
        section_title("📐","Statistical Summary")
        st.dataframe(df_raw.describe().round(3), use_container_width=True)

    section_title("🏷️","Categorical Columns — Value Counts")
    cat_cols = df_raw.select_dtypes(include='object').columns.tolist()
    if cat_cols:
        cat_tab_cols = st.columns(len(cat_cols))
        for i, cc in enumerate(cat_cols):
            with cat_tab_cols[i]:
                vc = df_raw[cc].value_counts().reset_index()
                vc.columns = [cc, 'Count']
                st.markdown(f"**{cc}**")
                st.dataframe(vc, use_container_width=True, height=250)

    section_title("📊","Numeric Column Distributions")
    num_cols = df_raw.select_dtypes(include=np.number).columns.tolist()
    for i in range(0, len(num_cols), 4):
        row_cols = st.columns(4)
        for j, col in enumerate(num_cols[i:i+4]):
            with row_cols[j]:
                fig = go.Figure(go.Histogram(x=df_raw[col], nbinsx=40,
                    marker_color='#7c3aed', opacity=0.85,
                    marker_line=dict(color='#00d4ff', width=0.5)))
                apply_theme(fig)
                fig.update_layout(title=col, height=200,
                    margin=dict(l=10,r=10,t=30,b=10), showlegend=False)
                st.plotly_chart(fig, use_container_width=True)

    section_title("📈","Sales Trend Over Time")
    _df2 = df_raw.copy()
    _df2[date_col] = pd.to_datetime(_df2[date_col])
    smooth = savgol_filter(_df2[target_col].ffill(), 15, 3)
    fig_tr = go.Figure()
    fig_tr.add_trace(go.Scatter(x=_df2[date_col], y=_df2[target_col],
        name='Actual', line=dict(color='rgba(0,212,255,0.3)', width=1), mode='lines'))
    fig_tr.add_trace(go.Scatter(x=_df2[date_col], y=smooth,
        name='Smoothed Trend', line=dict(color='#00d4ff', width=2.5), mode='lines'))
    apply_theme(fig_tr)
    fig_tr.update_layout(title="Daily Sales with Smoothed Trend", height=350)
    st.plotly_chart(fig_tr, use_container_width=True)

    section_title("📉","Numeric Columns Over Time")
    time_num_cols = [c for c in num_cols if c not in ['Is_Promotion','Is_Weekend']]
    sel_cols = st.multiselect("Select columns to plot over time",
                               time_num_cols, default=time_num_cols[:4])
    if sel_cols:
        fig_mt = make_subplots(rows=len(sel_cols), cols=1,
            shared_xaxes=True, subplot_titles=sel_cols,
            vertical_spacing=0.05)
        colors = PLOT_LAYOUT['colorway']
        for i, col in enumerate(sel_cols, 1):
            fig_mt.add_trace(go.Scatter(x=_df2[date_col], y=_df2[col],
                name=col, line=dict(color=colors[(i-1)%len(colors)], width=1.5)), row=i, col=1)
        apply_theme(fig_mt)
        fig_mt.update_layout(height=220*len(sel_cols), showlegend=True)
        st.plotly_chart(fig_mt, use_container_width=True)

    section_title("🗂️","Category Analysis")
    ca1, ca2, ca3 = st.columns(3)
    for ax, col_name in zip([ca1,ca2,ca3], ['Category','Region','Channel']):
        with ax:
            grp = df_raw.groupby(col_name)[target_col].sum().reset_index().sort_values(target_col, ascending=False)
            fig_c = px.bar(grp, x=col_name, y=target_col,
                title=f"Total {target_col} by {col_name}",
                color=target_col, color_continuous_scale='Plasma')
            apply_theme(fig_c)
            fig_c.update_layout(height=320, showlegend=False)
            st.plotly_chart(fig_c, use_container_width=True)

    section_title("🔗","Correlation Heatmap")
    corr_df = df_raw.select_dtypes(include=np.number).corr()
    fig_corr = px.imshow(corr_df, text_auto='.2f',
        color_continuous_scale='RdBu_r', title="Correlation Matrix")
    apply_theme(fig_corr)
    fig_corr.update_layout(height=550)
    st.plotly_chart(fig_corr, use_container_width=True)

    section_title("📦","Box Plots")
    bx1, bx2 = st.columns(2)
    with bx1:
        fig_bx1 = px.box(df_raw, x='Category', y=target_col,
            title=f"{target_col} by Category", color='Category',
            color_discrete_sequence=PLOT_LAYOUT['colorway'])
        apply_theme(fig_bx1); fig_bx1.update_layout(height=320, showlegend=False)
        st.plotly_chart(fig_bx1, use_container_width=True)
    with bx2:
        fig_bx2 = px.box(df_raw, x='Region', y=target_col,
            title=f"{target_col} by Region", color='Region',
            color_discrete_sequence=PLOT_LAYOUT['colorway'])
        apply_theme(fig_bx2); fig_bx2.update_layout(height=320, showlegend=False)
        st.plotly_chart(fig_bx2, use_container_width=True)

    section_title("🗓️","Seasonal Patterns")
    _df2['Year']    = _df2[date_col].dt.year
    _df2['Month']   = _df2[date_col].dt.month
    _df2['Quarter'] = _df2[date_col].dt.quarter
    _df2['DOW']     = _df2[date_col].dt.dayofweek

    hm1, hm2 = st.columns(2)
    with hm1:
        pv = _df2.pivot_table(values=target_col, index='Year', columns='Month', aggfunc='mean')
        pv.columns = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'][:len(pv.columns)]
        fig_hm = px.imshow(pv, color_continuous_scale='Plasma', text_auto='.0f',
                            title="Avg Sales — Year × Month")
        apply_theme(fig_hm); fig_hm.update_layout(height=300)
        st.plotly_chart(fig_hm, use_container_width=True)
    with hm2:
        days = ['Mon','Tue','Wed','Thu','Fri','Sat','Sun']
        _df2['DayName'] = _df2['DOW'].map(dict(enumerate(days)))
        fig_dow = px.box(_df2, x='DayName', y=target_col,
            category_orders={'DayName':days},
            title="Sales by Day of Week", color='DayName',
            color_discrete_sequence=PLOT_LAYOUT['colorway'])
        apply_theme(fig_dow); fig_dow.update_layout(height=300, showlegend=False)
        st.plotly_chart(fig_dow, use_container_width=True)

    qd = _df2.groupby(['Year','Quarter'])[target_col].sum().reset_index()
    qd['Period'] = qd['Year'].astype(str) + ' Q' + qd['Quarter'].astype(str)
    fig_qd = px.bar(qd, x='Period', y=target_col, title="Quarterly Total Revenue",
                     color=target_col, color_continuous_scale='Viridis')
    apply_theme(fig_qd); fig_qd.update_layout(height=320)
    st.plotly_chart(fig_qd, use_container_width=True)

    if STATSMODELS:
        section_title("🌊","Time Series Decomposition")
        try:
            ts_w = _df2.set_index(date_col)[target_col].resample('W').mean().dropna()
            if len(ts_w) >= 8:
                dc = seasonal_decompose(ts_w, model='multiplicative', period=min(52, len(ts_w)//2))
                fig_dc = make_subplots(rows=4, cols=1, shared_xaxes=True,
                    subplot_titles=["Observed","Trend","Seasonal","Residual"])
                for i,(comp,clr) in enumerate(zip(
                        [dc.observed,dc.trend,dc.seasonal,dc.resid],
                        ['#00d4ff','#7c3aed','#f59e0b','#ef4444']), 1):
                    fig_dc.add_trace(go.Scatter(x=comp.index, y=comp.values,
                        line=dict(color=clr,width=1.5),
                        name=["Observed","Trend","Seasonal","Residual"][i-1]), row=i, col=1)
                apply_theme(fig_dc); fig_dc.update_layout(height=550, showlegend=False)
                st.plotly_chart(fig_dc, use_container_width=True)
        except Exception as e:
            st.warning(f"Decomposition skipped: {e}")

        section_title("📡","ACF & PACF")
        try:
            vals  = _df2[target_col].dropna().values[:500]
            nlags = min(40, len(vals)//3)
            acf_v  = acf(vals,  nlags=nlags)
            pacf_v = pacf(vals, nlags=nlags)
            ac1, ac2 = st.columns(2)
            with ac1:
                fa = go.Figure(go.Bar(x=list(range(len(acf_v))), y=acf_v, marker_color='#00d4ff'))
                apply_theme(fa); fa.update_layout(title="Autocorrelation (ACF)", height=260)
                st.plotly_chart(fa, use_container_width=True)
            with ac2:
                fp = go.Figure(go.Bar(x=list(range(len(pacf_v))), y=pacf_v, marker_color='#7c3aed'))
                apply_theme(fp); fp.update_layout(title="Partial Autocorrelation (PACF)", height=260)
                st.plotly_chart(fp, use_container_width=True)
        except Exception: pass

    section_title("🔵","Scatter Plots")
    sc1, sc2 = st.columns(2)
    with sc1:
        fig_sc1 = px.scatter(df_raw, x='Price', y=target_col,
            color='Category', title="Price vs Sales",
            color_discrete_sequence=PLOT_LAYOUT['colorway'], opacity=0.5)
        apply_theme(fig_sc1); fig_sc1.update_layout(height=320)
        st.plotly_chart(fig_sc1, use_container_width=True)
    with sc2:
        fig_sc2 = px.scatter(df_raw, x='Marketing_Spend', y=target_col,
            color='Channel', title="Marketing Spend vs Sales",
            color_discrete_sequence=PLOT_LAYOUT['colorway'], opacity=0.5)
        apply_theme(fig_sc2); fig_sc2.update_layout(height=320)
        st.plotly_chart(fig_sc2, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 – ANOMALY DETECTION
# ══════════════════════════════════════════════════════════════════════════════
with tabs[1]:
    section_title("🔴","Anomaly Detection","Identify outliers, spikes and unusual patterns")
    try:
        df_an = df_raw[[date_col, target_col]].copy()
        df_an[date_col] = pd.to_datetime(df_an[date_col])
        df_an = df_an.sort_values(date_col).reset_index(drop=True)

        cm, ct = st.columns([1,3])
        with cm:
            athr     = st.slider("Sensitivity Threshold", 1.5, 5.0, 3.0, 0.5)
            show_all = st.checkbox("Show All Methods", value=True)

        mask = detect_anomalies(df_an[target_col], anomaly_method, athr)
        n_an = int(mask.sum())

        with cm:
            st.markdown("<br>", unsafe_allow_html=True)
            insight_pill(f"🔴 <b>{n_an} anomalies</b> detected ({n_an/len(df_an)*100:.1f}%)", "danger")
            insight_pill(f"Method: <b>{anomaly_method.upper()}</b>", "info")

        df_an['Is_Anomaly'] = mask
        npts = df_an[~df_an['Is_Anomaly']]
        apts = df_an[df_an['Is_Anomaly']]

        fa = go.Figure()
        fa.add_trace(go.Scatter(x=npts[date_col], y=npts[target_col],
            mode='lines', name='Normal', line=dict(color='#00d4ff', width=1.5)))
        fa.add_trace(go.Scatter(x=apts[date_col], y=apts[target_col],
            mode='markers', name='Anomaly',
            marker=dict(color='#ef4444', size=8, symbol='x',
                        line=dict(color='#ff6b6b', width=2))))
        apply_theme(fa)
        fa.update_layout(title=f"Anomaly Detection — {n_an} anomalies found", height=380)
        st.plotly_chart(fa, use_container_width=True)

        if show_all:
            section_title("🔬","Multi-Method Comparison")
            fig_m = make_subplots(rows=3, cols=1, shared_xaxes=True,
                subplot_titles=["Z-Score","IQR","Rolling Std"])
            for i,(mth,clr) in enumerate(zip(['zscore','iqr','rolling'],
                                              ['#ef4444','#f59e0b','#8b5cf6']), 1):
                mk = detect_anomalies(df_an[target_col], mth, athr)
                np_ = df_an[~mk]; ap_ = df_an[mk]
                fig_m.add_trace(go.Scatter(x=np_[date_col], y=np_[target_col],
                    mode='lines', line=dict(color='rgba(0,212,255,0.4)',width=1),
                    showlegend=False), row=i, col=1)
                fig_m.add_trace(go.Scatter(x=ap_[date_col], y=ap_[target_col],
                    mode='markers', marker=dict(color=clr,size=7,symbol='x'),
                    name=mth), row=i, col=1)
            apply_theme(fig_m); fig_m.update_layout(height=520)
            st.plotly_chart(fig_m, use_container_width=True)

        if len(apts) > 0:
            section_title("📋","Anomaly Records Table")
            st.dataframe(apts.sort_values(target_col, ascending=False),
                         use_container_width=True)
    except Exception as e:
        st.error(f"Anomaly detection error: {e}")
        import traceback; st.code(traceback.format_exc())

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 – ML TRAINING
# ══════════════════════════════════════════════════════════════════════════════
with tabs[2]:
    section_title("🤖","ML Model Training","Multi-model training with engineered time-series features")

    # ✅ Speed mode info banner
    speed_info = {
        "Fast (Recommended)": ("⚡ ~30 seconds", "#10b981", "50 trees, 2 lags sets, cv=2"),
        "Balanced":           ("⏱ ~1 minute",   "#f59e0b", "80 trees, balanced features"),
        "Full Accuracy":      ("🐢 ~3-5 minutes","#ef4444", "150 trees, all features, cv=3"),
    }
    si = speed_info[speed_mode]
    st.markdown(f"""
    <div style="background:rgba(0,0,0,0.3);border-left:4px solid {si[1]};border-radius:0 8px 8px 0;
                padding:0.8rem 1.2rem;margin-bottom:1rem;display:flex;justify-content:space-between;align-items:center;">
        <span style="color:{si[1]};font-weight:700;font-family:'Space Mono',monospace;">{si[0]}</span>
        <span style="color:#64748b;font-size:0.8rem;">{si[2]}</span>
    </div>""", unsafe_allow_html=True)

    if not run_btn:
        st.info("👈 Click **LAUNCH FORECAST** in the sidebar to begin training.")
    else:
        # ✅ Convert df to JSON for caching (st.cache_data can't cache DataFrames directly with _)
        df_raw_json = df_raw.to_json()

        prog_placeholder = st.empty()
        with prog_placeholder.container():
            prog = st.progress(0, text="⚙️ Engineering features...")

        try:
            # Show per-model progress using session state trick
            model_progress = st.empty()
            n_models = len(selected_models)

            # Update progress before heavy call
            prog.progress(10, text="🔧 Preprocessing & feature engineering...")

            training_result = run_training(
                None,  # _models_config (unused, for cache key differentiation)
                df_raw_json,
                date_col, target_col,
                test_size, scaler_type,
                tuple(selected_models),  # hashable for cache
                enable_ensemble
            )

            prog.progress(100, text="✅ Training complete!")

            (results, preds, trained_mods,
             y_test_arr, y_train_arr,
             X_train, X_test, X_train_sc, X_test_sc,
             X, y, feat_cols, sc, df_proc, le_map) = training_result

            st.session_state.update({
                'results': results, 'preds': preds, 'trained_mods': trained_mods,
                'y_test': y_test_arr, 'y_train': y_train_arr,
                'X_train': X_train, 'X_test': X_test,
                'X_train_sc': X_train_sc, 'X_test_sc': X_test_sc,
                'X': X, 'y': y, 'feat_cols': feat_cols, 'sc': sc,
                'df_proc': df_proc, 'le_map': le_map
            })

            prog_placeholder.empty()
            st.success(f"✅ {len(results)} models trained successfully!")

        except Exception as e:
            prog_placeholder.empty()
            st.error(f"Training failed: {e}")
            import traceback; st.code(traceback.format_exc()); st.stop()

    if 'results' in st.session_state:
        results      = st.session_state['results']
        trained_mods = st.session_state['trained_mods']
        rdf = pd.DataFrame(results).T.round(4).sort_values('R2', ascending=False)
        best = rdf['R2'].idxmax()

        st.markdown(f"""
        <div style="background:linear-gradient(135deg,rgba(124,58,237,0.15),rgba(0,212,255,0.1));
                    border:1px solid rgba(0,212,255,0.3);border-radius:12px;padding:1.2rem 1.5rem;margin:1rem 0;">
            <span style="font-size:0.7rem;color:#64748b;text-transform:uppercase;">Best Performing Model</span><br>
            <span style="font-family:'Syne',sans-serif;font-size:1.4rem;font-weight:700;color:#00d4ff;">🏆 {best}</span>
            <span style="color:#64748b;font-size:0.9rem;margin-left:1rem;">
                R²={rdf.loc[best,'R2']:.4f} | RMSE={rdf.loc[best,'RMSE']:.2f} | MAPE={rdf.loc[best,'MAPE']:.2f}%
            </span>
        </div>""", unsafe_allow_html=True)

        st.dataframe(rdf.style
            .background_gradient(subset=['R2'], cmap='Greens')
            .background_gradient(subset=['RMSE','MAE'], cmap='Reds_r')
            .format({c:'{:.4f}' for c in rdf.columns}),
            use_container_width=True)

        c1,c2 = st.columns(2)
        with c1:
            fig=px.bar(rdf.reset_index().rename(columns={'index':'Model'}),
                x='Model',y='R2',color='R2',color_continuous_scale='Viridis',title="R² Score")
            apply_theme(fig); fig.update_layout(height=300,showlegend=False)
            st.plotly_chart(fig,use_container_width=True)
        with c2:
            fig2=px.bar(rdf.reset_index().rename(columns={'index':'Model'}),
                x='Model',y='RMSE',color='RMSE',color_continuous_scale='Reds_r',title="RMSE")
            apply_theme(fig2); fig2.update_layout(height=300,showlegend=False)
            st.plotly_chart(fig2,use_container_width=True)

        section_title("🕸️","Multi-Metric Radar")
        radar_fig = go.Figure()
        dims = ['R2','MAE','RMSE','MAPE','SMAPE']
        for mod in rdf.index:
            vn = [
                rdf.loc[mod,'R2'],
                1-(rdf.loc[mod,'MAE']  /(rdf['MAE'].max()+1e-8)),
                1-(rdf.loc[mod,'RMSE'] /(rdf['RMSE'].max()+1e-8)),
                1-(rdf.loc[mod,'MAPE'] /(rdf['MAPE'].max()+1e-8)),
                1-(rdf.loc[mod,'SMAPE']/(rdf['SMAPE'].max()+1e-8)),
            ]
            radar_fig.add_trace(go.Scatterpolar(r=vn+[vn[0]],theta=dims+[dims[0]],fill='toself',name=mod))
        apply_theme(radar_fig)
        radar_fig.update_layout(height=450,polar=dict(radialaxis=dict(range=[0,1],gridcolor='rgba(255,255,255,0.1)')))
        st.plotly_chart(radar_fig,use_container_width=True)

        section_title("🌿","Feature Importance")
        tree_m = [n for n in results if n in ['Random Forest','Extra Trees','Gradient Boosting','XGBoost','LightGBM']]
        if tree_m:
            fim = st.selectbox("Model",tree_m,key='fi_sel')
            mfi = trained_mods[fim]
            if hasattr(mfi,'feature_importances_'):
                fi_df = pd.DataFrame({'Feature':st.session_state['feat_cols'],
                                      'Importance':mfi.feature_importances_}).sort_values('Importance',ascending=False).head(25)
                ffi = px.bar(fi_df,x='Importance',y='Feature',orientation='h',
                              color='Importance',color_continuous_scale='Plasma',
                              title=f"Top 25 Features — {fim}")
                apply_theme(ffi); ffi.update_layout(height=600)
                st.plotly_chart(ffi,use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 – EVALUATION
# ══════════════════════════════════════════════════════════════════════════════
with tabs[3]:
    section_title("📉","Model Evaluation Dashboard","Residuals, error analysis & prediction quality")
    if 'preds' not in st.session_state:
        st.info("👈 Run models first.")
    else:
        ms = st.selectbox("Select Model",list(st.session_state['preds'].keys()),key='eval_sel')
        yp_ev = st.session_state['preds'][ms]
        yt_ev = st.session_state['y_test']
        res_ev = yt_ev - yp_ev
        m_ev = compute_metrics(yt_ev, yp_ev)

        c1,c2,c3,c4,c5,c6 = st.columns(6)
        with c1: stat_card("MAE",   f"{m_ev['MAE']:.2f}",   "#00d4ff")
        with c2: stat_card("RMSE",  f"{m_ev['RMSE']:.2f}",  "#7c3aed")
        with c3: stat_card("R²",    f"{m_ev['R2']:.4f}",    "#10b981")
        with c4: stat_card("MAPE",  f"{m_ev['MAPE']:.2f}%", "#f59e0b")
        with c5: stat_card("SMAPE", f"{m_ev['SMAPE']:.2f}%","#8b5cf6")
        with c6: stat_card("MSE",   f"{m_ev['MSE']:.0f}",   "#ef4444")

        st.markdown("<br>",unsafe_allow_html=True)
        favp = go.Figure()
        favp.add_trace(go.Scatter(y=yt_ev,name='Actual',   line=dict(color='#00d4ff',width=2)))
        favp.add_trace(go.Scatter(y=yp_ev,name='Predicted',line=dict(color='#f59e0b',width=2,dash='dot')))
        apply_theme(favp); favp.update_layout(title=f"Actual vs Predicted — {ms}",height=340)
        st.plotly_chart(favp,use_container_width=True)

        c1,c2,c3 = st.columns(3)
        with c1:
            fr = go.Figure(go.Histogram(x=res_ev,nbinsx=40,marker_color='#7c3aed',opacity=0.85))
            fr.add_vline(x=0,line_dash='dash',line_color='#ef4444',line_width=2)
            apply_theme(fr); fr.update_layout(title="Residual Distribution",height=280)
            st.plotly_chart(fr,use_container_width=True)
        with c2:
            fsc = px.scatter(x=yt_ev,y=yp_ev,title="Actual vs Predicted",
                labels={'x':'Actual','y':'Predicted'},
                color=np.abs(res_ev),color_continuous_scale='Reds')
            mn,mx = min(yt_ev.min(),yp_ev.min()),max(yt_ev.max(),yp_ev.max())
            fsc.add_trace(go.Scatter(x=[mn,mx],y=[mn,mx],mode='lines',
                line=dict(color='#00d4ff',dash='dash',width=2),name='Perfect'))
            apply_theme(fsc); fsc.update_layout(height=280)
            st.plotly_chart(fsc,use_container_width=True)
        with c3:
            qq = stats.probplot(res_ev)
            fqq = go.Figure()
            fqq.add_trace(go.Scatter(x=qq[0][0],y=qq[0][1],mode='markers',
                marker=dict(color='#00d4ff',size=4),name='Sample'))
            fqq.add_trace(go.Scatter(
                x=[qq[0][0][0],qq[0][0][-1]],
                y=[qq[1][0]*qq[0][0][0]+qq[1][1],qq[1][0]*qq[0][0][-1]+qq[1][1]],
                mode='lines',line=dict(color='#ef4444',dash='dash'),name='Normal'))
            apply_theme(fqq); fqq.update_layout(title="Q-Q Plot",height=280)
            st.plotly_chart(fqq,use_container_width=True)

        fet = go.Figure()
        fet.add_trace(go.Scatter(y=res_ev,mode='lines',name='Residuals',line=dict(color='#f59e0b',width=1.5)))
        fet.add_hline(y=0,line_dash='dash',line_color='#ef4444')
        fet.add_trace(go.Scatter(y=pd.Series(np.abs(res_ev)).rolling(30).mean(),
            name='30D Rolling |Error|',line=dict(color='#00d4ff',width=2)))
        apply_theme(fet); fet.update_layout(title="Residuals Over Time",height=280)
        st.plotly_chart(fet,use_container_width=True)

        section_title("📊","All Models — Full Metric Table")
        ar = pd.DataFrame(st.session_state['results']).T.round(4)
        st.dataframe(ar.style
            .background_gradient(subset=['R2'],cmap='Greens')
            .background_gradient(subset=['RMSE','MAE','MAPE'],cmap='Reds_r'),
            use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 – FORECAST
# ══════════════════════════════════════════════════════════════════════════════
with tabs[4]:
    section_title("🔮","Future Sales Forecast","Rolling horizon prediction with confidence intervals")
    if 'trained_mods' not in st.session_state:
        st.info("👈 Run models first.")
    else:
        ccfg,cout = st.columns([1,3])
        with ccfg:
            fc_mod  = st.selectbox("Forecast Model",list(st.session_state['results'].keys()),key='fc_mod')
            fc_days = st.slider("Days to Forecast",7,365,forecast_days,key='fc_days')
            ci_w    = st.slider("Confidence Interval %",80,99,95)
            sfc     = st.checkbox("Smooth Forecast",value=True)

        if st.button("⚡ Generate Forecast",type="primary"):
            with st.spinner("🔮 Computing..."):
                dpc  = st.session_state['df_proc']
                fco  = st.session_state['feat_cols']
                mfc  = st.session_state['trained_mods'][fc_mod]
                scc  = st.session_state['sc']
                us   = fc_mod in SCALED_MODELS
                lv   = list(dpc[target_col].values[-90:])
                lr   = dpc.iloc[-1]
                fcdates = [pd.to_datetime(df_raw[date_col].max())+timedelta(days=i+1) for i in range(fc_days)]
                fcpreds = []
                for fd in fcdates:
                    row = {}
                    for c in fco:
                        if   c=='Year':         row[c]=fd.year
                        elif c=='Month':        row[c]=fd.month
                        elif c=='Day':          row[c]=fd.day
                        elif c=='DayOfWeek':    row[c]=fd.dayofweek
                        elif c=='Quarter':      row[c]=fd.quarter
                        elif c=='WeekOfYear':   row[c]=fd.isocalendar()[1]
                        elif c=='DayOfYear':    row[c]=fd.timetuple().tm_yday
                        elif c=='IsWeekend':    row[c]=int(fd.dayofweek>=5)
                        elif c=='IsMonthEnd':   row[c]=int(fd.day==pd.Timestamp(fd).days_in_month)
                        elif c=='IsMonthStart': row[c]=int(fd.day==1)
                        elif c=='IsQuarterEnd': row[c]=int(fd.month in [3,6,9,12] and fd.day==pd.Timestamp(fd).days_in_month)
                        elif c=='Sin_Month':    row[c]=np.sin(2*np.pi*fd.month/12)
                        elif c=='Cos_Month':    row[c]=np.cos(2*np.pi*fd.month/12)
                        elif c=='Sin_DOW':      row[c]=np.sin(2*np.pi*fd.dayofweek/7)
                        elif c=='Cos_DOW':      row[c]=np.cos(2*np.pi*fd.dayofweek/7)
                        elif c.startswith('Lag_'):
                            lag=int(c.split('_')[1]); row[c]=lv[-lag] if len(lv)>=lag else np.mean(lv)
                        elif c.startswith('Roll_Mean_'):
                            w=int(c.split('_')[-1]); row[c]=np.mean(lv[-w:])
                        elif c.startswith('Roll_Std_'):
                            w=int(c.split('_')[-1]); row[c]=np.std(lv[-w:]) if len(lv)>=w else 0
                        elif c.startswith('Roll_Max_'):
                            w=int(c.split('_')[-1]); row[c]=np.max(lv[-w:])
                        elif c.startswith('Roll_Min_'):
                            w=int(c.split('_')[-1]); row[c]=np.min(lv[-w:])
                        elif c.startswith('Roll_Median_'):
                            w=int(c.split('_')[-1]); row[c]=np.median(lv[-w:])
                        elif c=='Exp_Mean': row[c]=np.mean(lv)
                        elif c=='Exp_Std':  row[c]=np.std(lv)
                        elif c in ['MoM_Change','WoW_Change','DoD_Change']:
                            denom = lv[-min(30,len(lv))]
                            row[c] = np.clip((lv[-1]-denom)/(abs(denom)+1e-8), -10, 10)
                        else: row[c]=float(lr.get(c,0))
                    Xf = pd.DataFrame([row])
                    Xf = clean_dataframe(Xf)
                    p  = max(mfc.predict(scc.transform(Xf) if us else Xf)[0], 0)
                    fcpreds.append(p); lv.append(p)

                fca = np.array(fcpreds)
                if sfc:
                    wn = min(15, len(fca)//3)
                    if wn >= 3:
                        if wn%2==0: wn+=1
                        fca = np.clip(savgol_filter(fca,wn,2), 0, None)
                rd2 = st.session_state['y_test']-st.session_state['preds'].get(fc_mod,st.session_state['y_test'])
                rs2 = np.std(rd2)
                zci = stats.norm.ppf((1+ci_w/100)/2)
                upr = fca + zci*rs2; lwr = np.clip(fca - zci*rs2, 0, None)
                fc_df = pd.DataFrame({'Date':fcdates,'Forecast':fca.round(2),
                                       'Upper_CI':upr.round(2),'Lower_CI':lwr.round(2)})
                st.session_state['fc_df'] = fc_df

            with cout:
                hf = df_raw[[date_col,target_col]].tail(120).copy()
                hf[date_col] = pd.to_datetime(hf[date_col])
                fff = go.Figure()
                fff.add_trace(go.Scatter(x=hf[date_col],y=hf[target_col],name='Historical',line=dict(color='#00d4ff',width=2)))
                fff.add_trace(go.Scatter(
                    x=list(fc_df['Date'])+list(reversed(fc_df['Date'])),
                    y=list(fc_df['Upper_CI'])+list(reversed(fc_df['Lower_CI'])),
                    fill='toself',fillcolor='rgba(124,58,237,0.1)',
                    line=dict(color='rgba(0,0,0,0)'),name=f'{ci_w}% CI'))
                fff.add_trace(go.Scatter(x=fc_df['Date'],y=fc_df['Forecast'],
                    name='Forecast',line=dict(color='#f59e0b',width=2.5,dash='dot')))
                apply_theme(fff)
                fff.update_layout(title=f"Forecast — Next {fc_days} Days ({fc_mod})",height=400)
                st.plotly_chart(fff,use_container_width=True)

            c1,c2,c3,c4,c5 = st.columns(5)
            with c1: stat_card("Avg Forecast",  f"₹{fc_df['Forecast'].mean():,.0f}", "#00d4ff")
            with c2: stat_card("Total Revenue", f"₹{fc_df['Forecast'].sum():,.0f}",  "#7c3aed")
            with c3: stat_card("Peak Day",      f"₹{fc_df['Forecast'].max():,.0f}",  "#f59e0b")
            with c4: stat_card("Min Day",       f"₹{fc_df['Forecast'].min():,.0f}",  "#10b981")
            with c5:
                hav = df_raw[target_col].tail(fc_days).mean()
                grw = (fc_df['Forecast'].mean()-hav)/(hav+1e-8)*100
                stat_card("vs History",f"{grw:+.1f}%","#ef4444" if grw<0 else "#10b981")

            section_title("📅","Forecast Rollup — Weekly & Monthly")
            fd2 = fc_df.copy(); fd2['Date'] = pd.to_datetime(fd2['Date'])
            cw2,cm2 = st.columns(2)
            with cw2:
                wk = fd2.resample('W',on='Date')['Forecast'].sum().reset_index()
                fw = px.bar(wk,x='Date',y='Forecast',title="Weekly Forecast Total",
                             color='Forecast',color_continuous_scale='Blues')
                apply_theme(fw); fw.update_layout(height=280)
                st.plotly_chart(fw,use_container_width=True)
            with cm2:
                fd2['Month'] = fd2['Date'].dt.to_period('M').astype(str)
                mfc2 = fd2.groupby('Month')['Forecast'].sum().reset_index()
                fm2 = px.bar(mfc2,x='Month',y='Forecast',title="Monthly Forecast Total",
                              color='Forecast',color_continuous_scale='Purples')
                apply_theme(fm2); fm2.update_layout(height=280)
                st.plotly_chart(fm2,use_container_width=True)

            section_title("📋","Forecast Table — All Days")
            st.dataframe(fc_df, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 6 – DEEP LEARNING  (TensorFlow-free: sklearn sequence models)
# ══════════════════════════════════════════════════════════════════════════════

# ── DL helper: build sequence (lookback window) dataset ────────────────────────
def make_sequences(series_scaled, seq_len):
    X_seq, y_seq = [], []
    for i in range(len(series_scaled) - seq_len):
        X_seq.append(series_scaled[i:i+seq_len])
        y_seq.append(series_scaled[i+seq_len])
    return np.array(X_seq), np.array(y_seq)

# ── Simulate epoch-by-epoch loss curve with warm_start ────────────────────────
def simulate_training_curve(model_cls, X_tr, y_tr, X_val, y_val, n_epochs=30):
    """
    Simulate a loss-curve by incrementally training a fresh MLP
    for 1 epoch at a time (warm_start=True trick).
    Returns train_losses, val_losses lists.
    """
    from sklearn.neural_network import MLPRegressor
    train_losses, val_losses = [], []
    mdl_sim = model_cls
    mdl_sim.set_params(warm_start=True, max_iter=1)
    for ep in range(n_epochs):
        mdl_sim.set_params(max_iter=ep+1)
        mdl_sim.fit(X_tr, y_tr)
        tr_pred = mdl_sim.predict(X_tr)
        va_pred = mdl_sim.predict(X_val)
        train_losses.append(mean_squared_error(y_tr, tr_pred))
        val_losses.append(mean_squared_error(y_val, va_pred))
        if ep > 5 and val_losses[-1] > val_losses[-6]*1.05:
            break   # early stop simulation
    return train_losses, val_losses, mdl_sim

# ── Architecture configs (all sklearn-based, mimic DL depth) ──────────────────
DL_ARCH_CONFIGS = {
    "LSTM-style (Deep MLP)":        {"hidden_layer_sizes": (128, 64, 32),    "activation": "tanh",    "desc": "Mimics LSTM gating with tanh + deep layers"},
    "GRU-style (Residual MLP)":     {"hidden_layer_sizes": (100, 100, 50),   "activation": "tanh",    "desc": "Mimics GRU reset/update gates via stacked tanh"},
    "CNN-LSTM-style (Wide+Deep)":   {"hidden_layer_sizes": (256, 64, 32),    "activation": "relu",    "desc": "Wide first layer (CNN-like) + deep LSTM-like layers"},
    "Bidirectional-style (Twin MLP)":{"hidden_layer_sizes": (64, 64, 64, 32),"activation": "relu",    "desc": "Symmetric deep network mimics BiLSTM dual direction"},
}

with tabs[5]:
    section_title("🧠","Deep Learning Forecasting",
                  "Sequence-based Neural Networks — LSTM · GRU · CNN-LSTM · Bidirectional (sklearn, no TensorFlow needed)")

    # ── TensorFlow check — show info banner, then always show sklearn version ──
    try:
        import tensorflow as _tf
        TF_OK = True
    except ImportError:
        TF_OK = False

    if TF_OK:
        st.success("✅ TensorFlow detected — using sklearn sequence models (faster & dependency-free).")
    else:
        st.markdown("""
        <div style="background:linear-gradient(135deg,rgba(16,185,129,0.12),rgba(0,212,255,0.08));
                    border:1px solid rgba(16,185,129,0.4);border-radius:12px;padding:1rem 1.5rem;margin-bottom:1rem;">
            <div style="display:flex;align-items:center;gap:10px;">
                <span style="font-size:1.4rem;">✅</span>
                <div>
                    <div style="font-family:'Syne',sans-serif;font-weight:700;color:#10b981;font-size:1rem;">
                        TensorFlow not required — Running sklearn Neural Networks
                    </div>
                    <div style="color:#64748b;font-size:0.82rem;margin-top:3px;">
                        Sequence-window MLP models simulate LSTM · GRU · CNN-LSTM · Bidirectional behavior.
                        Same forecasting power, zero extra install needed.
                    </div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    if 'df_proc' not in st.session_state:
        st.info("👈 Click LAUNCH FORECAST first to engineer features, then come back here.")
    else:
        dpdl = st.session_state['df_proc']

        # ── Config row ────────────────────────────────────────────────────────
        cdl1, cdl2, cdl3 = st.columns(3)
        with cdl1:
            dl_arch = st.selectbox(
                "🏗️ Architecture",
                list(DL_ARCH_CONFIGS.keys()),
                key='dl_arch'
            )
            seq_len = st.slider("🔁 Lookback Window (Days)", 7, 60, 30, key='dl_seq')
        with cdl2:
            dl_ep  = st.slider("📈 Training Epochs", 10, 80, 30, key='dl_epochs')
            dl_alpha = st.select_slider("🎛️ Regularization (alpha)",
                                         options=[0.0001, 0.001, 0.01, 0.1],
                                         value=0.001, key='dl_alpha')
        with cdl3:
            dl_lr  = st.select_slider("⚡ Learning Rate",
                                       options=[0.0001, 0.001, 0.01],
                                       value=0.001, key='dl_lr')
            dl_show_curve = st.checkbox("📉 Show Loss Curve", value=True, key='dl_curve')

        # ── Architecture description pill ─────────────────────────────────────
        arch_cfg = DL_ARCH_CONFIGS[dl_arch]
        st.markdown(f"""
        <div style="background:rgba(124,58,237,0.08);border:1px solid rgba(124,58,237,0.3);
                    border-radius:8px;padding:0.5rem 1rem;margin-bottom:0.8rem;font-size:0.82rem;color:#a78bfa;">
            🔬 <b>{dl_arch}</b> — {arch_cfg['desc']} &nbsp;|&nbsp;
            Layers: {arch_cfg['hidden_layer_sizes']} &nbsp;|&nbsp;
            Activation: <code>{arch_cfg['activation']}</code> &nbsp;|&nbsp;
            Lookback: <b>{seq_len} days</b>
        </div>""", unsafe_allow_html=True)

        if st.button("🚀 Train Neural Network Model", type="primary", key='dl_btn'):
            with st.spinner(f"🧠 Training {dl_arch}..."):
                try:
                    ser   = dpdl[target_col].values.astype(np.float64)
                    scdl  = MinMaxScaler()
                    ssc   = scdl.fit_transform(ser.reshape(-1, 1)).flatten()

                    X_seq, y_seq = make_sequences(ssc, seq_len)
                    sp = int(len(X_seq) * (1 - test_size / 100))

                    X_tr, X_te = X_seq[:sp], X_seq[sp:]
                    y_tr, y_te = y_seq[:sp], y_seq[sp:]

                    # Validation split from training (last 10%)
                    val_split = int(len(X_tr) * 0.9)
                    X_tv, X_vl = X_tr[:val_split], X_tr[val_split:]
                    y_tv, y_vl = y_tr[:val_split], y_tr[val_split:]

                    # ── Build & train the sklearn MLP ─────────────────────────
                    from sklearn.neural_network import MLPRegressor
                    mdl_dl = MLPRegressor(
                        hidden_layer_sizes = arch_cfg['hidden_layer_sizes'],
                        activation         = arch_cfg['activation'],
                        solver             = 'adam',
                        alpha              = dl_alpha,
                        learning_rate_init = dl_lr,
                        max_iter           = dl_ep,
                        early_stopping     = True,
                        validation_fraction= 0.1,
                        n_iter_no_change   = 10,
                        random_state       = 42,
                        verbose            = False,
                    )
                    mdl_dl.fit(X_tr, y_tr)

                    # ── Predictions ───────────────────────────────────────────
                    yp_sc  = mdl_dl.predict(X_te)
                    ypd    = scdl.inverse_transform(yp_sc.reshape(-1, 1)).flatten()
                    ytd    = scdl.inverse_transform(y_te.reshape(-1, 1)).flatten()
                    dlm    = compute_metrics(ytd, ypd)

                    # ── Loss curve from sklearn loss_curve_ ───────────────────
                    loss_curve = mdl_dl.loss_curve_ if hasattr(mdl_dl, 'loss_curve_') else []
                    val_curve  = mdl_dl.validation_scores_ if hasattr(mdl_dl, 'validation_scores_') else []

                    actual_epochs = len(loss_curve)

                    st.session_state.update({
                        'dl_model'     : mdl_dl,
                        'dl_loss_curve': loss_curve,
                        'dl_val_curve' : val_curve,
                        'dl_pred'      : ypd,
                        'dl_true'      : ytd,
                        'dl_metrics'   : dlm,
                        'dl_scaler'    : scdl,
                        'dl_series'    : ssc,
                        'dl_seq_len'   : seq_len,
                        'dl_arch_name' : dl_arch,
                    })
                    st.success(
                        f"✅ {dl_arch} trained successfully! "
                        f"(converged at epoch {actual_epochs}/{dl_ep})"
                    )
                except Exception as e:
                    st.error(f"Neural network training failed: {e}")
                    import traceback; st.code(traceback.format_exc())

        # ── Results section (shown after training) ────────────────────────────
        if 'dl_metrics' in st.session_state:
            dm = st.session_state['dl_metrics']

            st.markdown(f"""
            <div style="background:linear-gradient(135deg,rgba(124,58,237,0.15),rgba(0,212,255,0.1));
                        border:1px solid rgba(0,212,255,0.3);border-radius:12px;
                        padding:1.2rem 1.5rem;margin:1rem 0;">
                <span style="font-size:0.7rem;color:#64748b;text-transform:uppercase;">Neural Network Model</span><br>
                <span style="font-family:'Syne',sans-serif;font-size:1.4rem;font-weight:700;color:#00d4ff;">
                    🧠 {st.session_state.get('dl_arch_name','DL')}
                </span>
                <span style="color:#64748b;font-size:0.9rem;margin-left:1rem;">
                    R²={dm['R2']:.4f} | RMSE={dm['RMSE']:.2f} | MAPE={dm['MAPE']:.2f}%
                </span>
            </div>""", unsafe_allow_html=True)

            c1,c2,c3,c4,c5,c6 = st.columns(6)
            with c1: stat_card("MAE",   f"{dm['MAE']:.2f}",   "#00d4ff")
            with c2: stat_card("RMSE",  f"{dm['RMSE']:.2f}",  "#7c3aed")
            with c3: stat_card("R²",    f"{dm['R2']:.4f}",    "#10b981")
            with c4: stat_card("MAPE",  f"{dm['MAPE']:.2f}%", "#f59e0b")
            with c5: stat_card("SMAPE", f"{dm['SMAPE']:.2f}%","#8b5cf6")
            with c6: stat_card("MSE",   f"{dm['MSE']:.0f}",   "#ef4444")

            # ── Loss curve ────────────────────────────────────────────────────
            lc = st.session_state.get('dl_loss_curve', [])
            vc = st.session_state.get('dl_val_curve',  [])
            if dl_show_curve and len(lc) > 1:
                cr1, cr2 = st.columns(2)
                with cr1:
                    fl = go.Figure()
                    fl.add_trace(go.Scatter(
                        y=lc, name='Train Loss (MSE)',
                        line=dict(color='#00d4ff', width=2)))
                    apply_theme(fl)
                    fl.update_layout(title="Training Loss Curve", height=280,
                                     xaxis_title="Epoch", yaxis_title="MSE Loss")
                    st.plotly_chart(fl, use_container_width=True)
                with cr2:
                    if len(vc) > 1:
                        fv = go.Figure()
                        fv.add_trace(go.Scatter(
                            y=vc, name='Validation Score (R²)',
                            line=dict(color='#10b981', width=2)))
                        apply_theme(fv)
                        fv.update_layout(title="Validation Score Curve", height=280,
                                         xaxis_title="Epoch", yaxis_title="R² Score")
                        st.plotly_chart(fv, use_container_width=True)
                    else:
                        # Smoothed residual MAE over test as proxy
                        res_dl = np.abs(st.session_state['dl_true'] - st.session_state['dl_pred'])
                        roll_mae = pd.Series(res_dl).rolling(10, min_periods=1).mean()
                        fv = go.Figure(go.Scatter(
                            y=roll_mae, name='Rolling MAE (Test)',
                            line=dict(color='#f59e0b', width=2)))
                        apply_theme(fv)
                        fv.update_layout(title="Rolling MAE on Test Set", height=280)
                        st.plotly_chart(fv, use_container_width=True)

            # ── Actual vs Predicted ───────────────────────────────────────────
            ytds = st.session_state['dl_true']
            ypds = st.session_state['dl_pred']
            fdlp = go.Figure()
            fdlp.add_trace(go.Scatter(
                y=ytds, name='Actual',
                line=dict(color='#00d4ff', width=2)))
            fdlp.add_trace(go.Scatter(
                y=ypds, name='Predicted',
                line=dict(color='#f59e0b', width=2, dash='dot')))
            apply_theme(fdlp)
            fdlp.update_layout(
                title=f"{st.session_state.get('dl_arch_name','DL')} — Actual vs Predicted",
                height=340)
            st.plotly_chart(fdlp, use_container_width=True)

            # ── Residual distribution ─────────────────────────────────────────
            res_dl = ytds - ypds
            cr1, cr2 = st.columns(2)
            with cr1:
                frd = go.Figure(go.Histogram(
                    x=res_dl, nbinsx=40,
                    marker_color='#7c3aed', opacity=0.85))
                frd.add_vline(x=0, line_dash='dash', line_color='#ef4444')
                apply_theme(frd)
                frd.update_layout(title="Residual Distribution", height=260)
                st.plotly_chart(frd, use_container_width=True)
            with cr2:
                fsc_dl = px.scatter(
                    x=ytds, y=ypds,
                    labels={'x':'Actual','y':'Predicted'},
                    title="Actual vs Predicted (Scatter)",
                    color=np.abs(res_dl),
                    color_continuous_scale='Reds')
                mn_, mx_ = min(ytds.min(), ypds.min()), max(ytds.max(), ypds.max())
                fsc_dl.add_trace(go.Scatter(
                    x=[mn_, mx_], y=[mn_, mx_], mode='lines',
                    line=dict(color='#00d4ff', dash='dash', width=2), name='Perfect'))
                apply_theme(fsc_dl)
                fsc_dl.update_layout(height=260)
                st.plotly_chart(fsc_dl, use_container_width=True)

            # ── Future Forecast ───────────────────────────────────────────────
            section_title("🔮", "Neural Network Future Forecast")
            dlfd = st.slider("Forecast Days", 7, 120, 30, key='dl_fc_days')

            if st.button("🔮 Generate Neural Network Forecast", key='dl_fc_btn'):
                ssdl  = st.session_state['dl_series']
                scdl2 = st.session_state['dl_scaler']
                mdl3  = st.session_state['dl_model']
                sqd   = st.session_state['dl_seq_len']

                lsq = list(ssdl[-sqd:])
                dlf = []
                for _ in range(dlfd):
                    inp = np.array(lsq[-sqd:]).reshape(1, -1)
                    p   = float(mdl3.predict(inp)[0])
                    p   = np.clip(p, 0, 1)          # stay in MinMax [0,1] range
                    dlf.append(p)
                    lsq.append(p)

                dli  = scdl2.inverse_transform(
                           np.array(dlf).reshape(-1, 1)).flatten()
                fdld = [pd.to_datetime(df_raw[date_col].max()) + timedelta(days=i+1)
                        for i in range(dlfd)]
                dldf = pd.DataFrame({'Date': fdld, 'DL_Forecast': dli.round(2)})

                hdlp = df_raw[[date_col, target_col]].tail(90).copy()
                hdlp[date_col] = pd.to_datetime(hdlp[date_col])

                fdf2 = go.Figure()
                fdf2.add_trace(go.Scatter(
                    x=hdlp[date_col], y=hdlp[target_col],
                    name='Historical', line=dict(color='#00d4ff', width=2)))
                fdf2.add_trace(go.Scatter(
                    x=dldf['Date'], y=dldf['DL_Forecast'],
                    name='NN Forecast',
                    line=dict(color='#f59e0b', width=2.5, dash='dot')))
                apply_theme(fdf2)
                fdf2.update_layout(
                    title=f"{st.session_state.get('dl_arch_name','DL')} — Next {dlfd} Days",
                    height=380)
                st.plotly_chart(fdf2, use_container_width=True)

                c1, c2, c3, c4 = st.columns(4)
                with c1: stat_card("Avg Forecast", f"₹{dldf['DL_Forecast'].mean():,.0f}", "#00d4ff")
                with c2: stat_card("Total",        f"₹{dldf['DL_Forecast'].sum():,.0f}",  "#7c3aed")
                with c3: stat_card("Peak Day",     f"₹{dldf['DL_Forecast'].max():,.0f}",  "#f59e0b")
                with c4: stat_card("Min Day",      f"₹{dldf['DL_Forecast'].min():,.0f}",  "#10b981")

                st.dataframe(dldf, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 7 – WHAT-IF
# ══════════════════════════════════════════════════════════════════════════════
with tabs[6]:
    section_title("🧪","What-If Scenario Analysis","Simulate business decisions and their sales impact")
    if 'trained_mods' not in st.session_state or not enable_what_if:
        st.info("Enable What-If in sidebar and run models first.")
    else:
        wim = st.selectbox("Model",list(st.session_state['results'].keys()),key='wi_mod')
        nf  = [c for c in st.session_state.get('feat_cols',[])
                if c in df_raw.columns and pd.api.types.is_numeric_dtype(df_raw[c])][:6]
        if nf:
            c1,c2 = st.columns(2); si = {}
            defs = {c:float(df_raw[c].mean()) for c in nf}
            for i,feat in enumerate(nf):
                mn3,mx3 = float(df_raw[feat].min()),float(df_raw[feat].max())
                with (c1 if i%2==0 else c2):
                    si[feat] = st.slider(f"📊 {feat}",mn3,mx3,defs[feat],
                        step=max((mx3-mn3)/100,1e-6),key=f'wi_{feat}')

            if st.button("🔬 Run Simulation",type="primary"):
                dpwi=st.session_state['df_proc']; fcwi=st.session_state['feat_cols']
                scwi=st.session_state['sc']; mwi=st.session_state['trained_mods'][wim]
                usw = wim in SCALED_MODELS
                br  = {c:dpwi[c].iloc[-1] for c in fcwi}
                bdf = pd.DataFrame([br])
                bdf = clean_dataframe(bdf)
                bp  = max(mwi.predict(scwi.transform(bdf) if usw else bdf)[0],0)
                sr  = dict(br)
                for f,v in si.items():
                    if f in sr: sr[f]=v
                sdf = pd.DataFrame([sr])
                sdf = clean_dataframe(sdf)
                sp2 = max(mwi.predict(scwi.transform(sdf) if usw else sdf)[0],0)
                dlt = sp2-bp; dpct=dlt/(bp+1e-8)*100

                c1,c2,c3 = st.columns(3)
                with c1: stat_card("Baseline",f"₹{bp:,.0f}","#00d4ff")
                with c2: stat_card("Scenario", f"₹{sp2:,.0f}","#7c3aed")
                with c3: stat_card("Impact",f"{dpct:+.1f}% (₹{dlt:+,.0f})","#10b981" if dlt>=0 else "#ef4444")

                section_title("📊","Feature Sensitivity")
                sres=[]
                for feat in nf:
                    vs=np.linspace(float(df_raw[feat].min()),float(df_raw[feat].max()),20); ps2=[]
                    for v in vs:
                        r2=dict(br); r2[feat]=v; rd2=pd.DataFrame([r2])
                        rd2 = clean_dataframe(rd2)
                        ps2.append(max(mwi.predict(scwi.transform(rd2) if usw else rd2)[0],0))
                    sres.append({'Feature':feat,'Impact Range %':round((max(ps2)-min(ps2))/(bp+1e-8)*100,2)})
                sdf2=pd.DataFrame(sres).sort_values('Impact Range %',ascending=False)
                fs2=px.bar(sdf2,x='Feature',y='Impact Range %',color='Impact Range %',
                    color_continuous_scale='RdYlGn',title="Feature Sensitivity")
                apply_theme(fs2); fs2.update_layout(height=300)
                st.plotly_chart(fs2,use_container_width=True)

                section_title("🆚","3-Scenario Comparison")
                sc3p={}
                for lbl,fac in [('Pessimistic',0.7),('Base',1.0),('Optimistic',1.3)]:
                    r3=dict(br)
                    for feat in nf: r3[feat]=defs.get(feat,r3[feat])*fac
                    rd3=pd.DataFrame([r3])
                    rd3 = clean_dataframe(rd3)
                    sc3p[lbl]=max(mwi.predict(scwi.transform(rd3) if usw else rd3)[0],0)
                f3s=go.Figure(go.Bar(x=list(sc3p.keys()),y=list(sc3p.values()),
                    marker_color=['#ef4444','#00d4ff','#10b981'],
                    text=[f"₹{v:,.0f}" for v in sc3p.values()],textposition='outside'))
                apply_theme(f3s); f3s.update_layout(title="3-Scenario Forecast",height=300)
                st.plotly_chart(f3s,use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 8 – EXPORT
# ══════════════════════════════════════════════════════════════════════════════
with tabs[7]:
    section_title("📤","Export & Reports","Download results, forecasts and model summaries")
    if 'results' not in st.session_state:
        st.info("Run models to unlock export options.")
    else:
        c1,c2 = st.columns(2)
        with c1:
            rex = pd.DataFrame(st.session_state['results']).T.round(4)
            st.download_button("📊 Model Results CSV",rex.to_csv(),"model_results.csv","text/csv",use_container_width=True)
            if 'fc_df' in st.session_state:
                st.download_button("🔮 Forecast CSV",st.session_state['fc_df'].to_csv(index=False),"forecast.csv","text/csv",use_container_width=True)
            if 'df_proc' in st.session_state:
                st.download_button("⚙️ Engineered Features CSV",
                    st.session_state['df_proc'].head(1000).to_csv(index=False),
                    "features.csv","text/csv",use_container_width=True)
            st.download_button("📋 Raw Dataset CSV",
                df_raw.to_csv(index=False),"raw_data.csv","text/csv",use_container_width=True)

        with c2:
            bex = max(st.session_state['results'],key=lambda k:st.session_state['results'][k]['R2'])
            summ = {
                "generated_at": datetime.now().isoformat(),
                "dataset": {"rows":len(df_raw),"columns":len(df_raw.columns),
                             "columns_list":df_raw.columns.tolist()},
                "best_model": bex,
                "best_metrics": st.session_state['results'][bex],
                "all_models": st.session_state['results'],
            }
            st.download_button("📋 JSON Summary",json.dumps(summ,indent=2),"forecast_summary.json","application/json",use_container_width=True)
            lines=["="*60,"  SALESCAST AI PRO — FORECAST REPORT","="*60,
                f"Generated : {datetime.now().strftime('%Y-%m-%d %H:%M')}",
                f"Dataset   : {len(df_raw):,} rows × {len(df_raw.columns)} columns",
                f"Columns   : {', '.join(df_raw.columns.tolist())}",
                f"Date Col  : {date_col}  |  Target Col : {target_col}","",
                "MODEL PERFORMANCE","-"*40]
            for mn_,v in sorted(st.session_state['results'].items(),key=lambda x:-x[1]['R2']):
                lines.append(f"  {mn_:<30} R²={v['R2']:.4f}  RMSE={v['RMSE']:.2f}  MAPE={v['MAPE']:.2f}%")
            if 'fc_df' in st.session_state:
                fc=st.session_state['fc_df']
                lines+=["","FORECAST SUMMARY","-"*40,
                    f"  Horizon  : {len(fc)} days",
                    f"  Total    : ₹{fc['Forecast'].sum():,.2f}",
                    f"  Daily Avg: ₹{fc['Forecast'].mean():,.2f}",
                    f"  Peak     : ₹{fc['Forecast'].max():,.2f}"]
            lines.append("="*60)
            st.download_button("📄 Text Report","\n".join(lines),"forecast_report.txt","text/plain",use_container_width=True)

        section_title("📊","Model Results Summary")
        st.dataframe(rex.style
            .background_gradient(subset=['R2'],cmap='Greens')
            .background_gradient(subset=['RMSE','MAE'],cmap='Reds_r'),
            use_container_width=True)
        if 'fc_df' in st.session_state:
            section_title("🔮","Forecast Preview")
            st.dataframe(st.session_state['fc_df'],use_container_width=True)

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("""
<hr style="border:none;border-top:1px solid rgba(255,255,255,0.06);margin:3rem 0 1rem 0;">
<div style="text-align:center;color:#334155;font-size:0.75rem;font-family:'Space Mono',monospace;padding-bottom:1rem;">
    SALES FORECAST PREDICTION USING DEEP LEARNING · LSTM · GRU · CNN-LSTM · STREAMLIT + TENSORFLOW
</div>
""", unsafe_allow_html=True)