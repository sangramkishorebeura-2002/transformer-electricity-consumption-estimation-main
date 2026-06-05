import streamlit as st
import torch
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from transformer import TransformerRegressor

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="⚡ Energy AI Dashboard",
    page_icon="⚡",
    layout="wide"
)

# -----------------------------
# LOAD MODEL
# -----------------------------
@st.cache_resource
def load_model():
    model = TransformerRegressor()
    model.load_state_dict(torch.load("transformer_energy_model.pth", map_location="cpu"))
    model.eval()
    return model

model = load_model()

# -----------------------------
# LOAD DATA
# -----------------------------
df = pd.read_csv("cleaned_power_consumption.csv")

# -----------------------------
# SIDEBAR
# -----------------------------
st.sidebar.title("⚙️ Controls")

mode = st.sidebar.radio("Select Mode", ["Manual Input", "Use Dataset"])

# -----------------------------
# TITLE
# -----------------------------
st.markdown("""
# ⚡ Smart Electricity Forecasting
### Transformer-based AI Prediction Dashboard
""")

# -----------------------------
# DATA SELECTION
# -----------------------------
if mode == "Use Dataset":
    start_idx = st.sidebar.slider("Select Time Window", 0, len(df)-25, 0)
    
    if "values" in df.columns:
        input_values = df["values"].values[start_idx:start_idx+24]
    else:
        input_values = np.random.rand(24)

else:
    input_values = []
    st.subheader("🎛️ Adjust Last 24 Hours")

    cols = st.columns(6)
    for i in range(24):
        with cols[i % 6]:
            val = st.slider(f"H{i+1}", 0.0, 1.0, float(0.5))
            input_values.append(val)

# -----------------------------
# PREDICTION
# -----------------------------
x = np.array(input_values).reshape(1, 24, 1)
x_tensor = torch.tensor(x, dtype=torch.float32)

with torch.no_grad():
    prediction = model(x_tensor).item()

# -----------------------------
# METRICS
# -----------------------------
col1, col2, col3 = st.columns(3)

col1.metric("⚡ Next Hour Prediction", f"{prediction:.4f}")
col2.metric("📊 Avg Input", f"{np.mean(input_values):.4f}")
col3.metric("📈 Max Input", f"{np.max(input_values):.4f}")

# -----------------------------
# INTERACTIVE PLOT (3D STYLE LOOK)
# -----------------------------
st.subheader("📊 Consumption Trend")

fig = go.Figure()

fig.add_trace(go.Scatter(
    y=input_values,
    mode='lines+markers',
    line=dict(width=4),
    marker=dict(size=8),
    name="Past 24 Hours"
))

fig.add_trace(go.Scatter(
    x=[24],
    y=[prediction],
    mode='markers',
    marker=dict(size=12),
    name="Prediction"
))

fig.update_layout(
    template="plotly_dark",
    title="⚡ Time Series Forecast",
    xaxis_title="Time Step",
    yaxis_title="Consumption",
    hovermode="x unified"
)

st.plotly_chart(fig, use_container_width=True)

# -----------------------------
# 3D VISUALIZATION 🔥
# -----------------------------
st.subheader("🧠 3D Pattern Visualization")

x_vals = list(range(24))
y_vals = input_values
z_vals = [prediction]*24

fig3d = go.Figure(data=[go.Scatter3d(
    x=x_vals,
    y=y_vals,
    z=z_vals,
    mode='lines+markers',
    marker=dict(size=5),
    line=dict(width=3)
)])

fig3d.update_layout(
    template="plotly_dark",
    scene=dict(
        xaxis_title='Time',
        yaxis_title='Consumption',
        zaxis_title='Prediction Level'
    ),
    margin=dict(l=0, r=0, b=0, t=30)
)

st.plotly_chart(fig3d, use_container_width=True)

# -----------------------------
# FOOTER
# -----------------------------
st.markdown("---")
st.markdown("🚀 Built with Transformer + Streamlit | By Siddhant")