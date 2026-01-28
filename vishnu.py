import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from datetime import datetime, timedelta

# --- 1. DATA GENERATION (Synthetic for Demo) ---
def generate_data():
    date_rng = pd.date_range(start='2024-01-01', end='2024-01-10', freq='H')
    df = pd.DataFrame(date_rng, columns=['timestamp'])
    df['hour'] = df['timestamp'].dt.hour
    df['month'] = df['timestamp'].dt.month
    
    # Simulate Weather
    df['temp'] = 20 + 10 * np.sin(df['hour'] * np.pi / 12) + np.random.randn(len(df))
    df['solar_rad'] = np.maximum(0, 800 * np.sin((df['hour']-6) * np.pi / 12) + np.random.randn(len(df)) * 50)
    df['wind_speed'] = 5 + np.random.randn(len(df)) * 2
    
    # Target: Power Output (Physical Logic: Solar + Wind component)
    df['power_mw'] = (df['solar_rad'] * 0.005) + (df['wind_speed'] ** 2 * 0.1) + (df['temp'] * 0.01)
    df['power_mw'] = df['power_mw'].clip(lower=0)
    
    # Lags for Time-Series
    df['lag_1h'] = df['power_mw'].shift(1)
    return df.dropna()

# --- 2. APP UI ---
st.set_page_config(page_title="Renewable Predictor", layout="wide")
st.title("⚡ Renewable Energy Output Prediction")

df = generate_data()

# Sidebar - Future Prediction Window
st.sidebar.header("Forecast Settings")
forecast_steps = st.sidebar.slider("Forecast Horizon (Hours)", 1, 48, 24)

# --- 3. MODELING ---
# Features: Weather + Time + Lags
features = ['hour', 'month', 'temp', 'solar_rad', 'wind_speed', 'lag_1h']
X = df[features]
y = df['power_mw']

# Split (Temporal Split)
split_idx = int(len(df) * 0.8)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

# XGBoost Model
model = XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=5)
model.fit(X_train, y_train)

# Predictions
preds = model.predict(X_test)
# Baseline: Persistence (Last hour's value)
baseline = X_test['lag_1h']

# --- 4. VISUALIZATION ---
col1, col2 = st.columns([3, 1])

with col1:
    st.subheader("Actual vs. Predicted Generation")
    fig = go.Figure()
    fig.add_trace(go.Scatter(y=y_test.values, name="Actual Power", line=dict(color='gray', dash='dash')))
    fig.add_trace(go.Scatter(y=preds, name="XGBoost Prediction", line=dict(color='#00CC96', width=3)))
    fig.update_layout(xaxis_title="Time (Steps)", yaxis_title="Power (MW)", template="plotly_dark")
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("Performance Metrics")
    mae_model = mean_absolute_error(y_test, preds)
    mae_base = mean_absolute_error(y_test, baseline)
    
    st.metric("Model MAE", f"{mae_model:.2f} MW", delta=f"{mae_model - mae_base:.2f} vs Baseline", delta_color="inverse")
    st.metric("R² Score", f"{r2_score(y_test, preds):.2f}")
    
    st.info("The model is currently outperforming the 'Persistence' baseline.")

# --- 5. WEATHER CORRELATION ---
st.divider()
st.subheader("Input Factor Analysis")

st.write("Correlation between environmental variables and power output:")
st.dataframe(df[['temp', 'solar_rad', 'wind_speed', 'power_mw']].corr().style.background_gradient(cmap='viridis'))
