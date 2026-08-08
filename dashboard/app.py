# dashboard/app.py

import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path
import sys


# -----------------------------
# Project Path
# -----------------------------
BASE_DIR = Path(__file__).resolve().parent.parent

# Add project root to Python path
sys.path.insert(0, str(BASE_DIR))

# Now import from src
from src.monitoring_simple import log_prediction


# -----------------------------
# Page Settings
# -----------------------------
st.set_page_config(
    page_title="RetailPulse",
    layout="wide"
)

st.title("📊 RetailPulse - Retail Analytics Dashboard")

# -----------------------------
# File Paths
# -----------------------------
RFM_FILE = BASE_DIR / "data" / "processed" / "rfm_segmented.csv"
FORECAST_FILE = BASE_DIR / "data" / "processed" / "forecast.csv"

# -----------------------------
# Load RFM Data
# -----------------------------
@st.cache_data
def load_rfm():

    if not RFM_FILE.exists():
        st.error(f"File not found:\n{RFM_FILE}")
        st.stop()

    return pd.read_csv(RFM_FILE)

rfm = load_rfm()

# -----------------------------
# Sidebar
# -----------------------------
page = st.sidebar.radio(
    "Select Page",
    [
        "Demand Forecast",
        "Customer Segmentation",
        "Churn Risk",
        "Inventory"
    ]
)

# ======================================================
# Demand Forecast
# ======================================================

if page == "Demand Forecast":

    st.header("Demand Forecast")

    log_prediction(
    "prophet",
    "forecast request",
    "success"
)

    if not FORECAST_FILE.exists():
        st.error(f"Forecast file not found:\n{FORECAST_FILE}")
        st.stop()

    forecast = pd.read_csv(
        FORECAST_FILE,
        parse_dates=["ds"]
    )

    fig = px.line(
        forecast,
        x="ds",
        y=["yhat", "yhat_lower", "yhat_upper"],
        title="30 Days Demand Forecast"
    )

    st.plotly_chart(fig, use_container_width=True)

    uplift = st.slider(
        "Promotion Uplift (%)",
        min_value=0,
        max_value=50,
        value=0
    )

    forecast["adjusted"] = forecast["yhat"] * (1 + uplift / 100)

    st.subheader("Adjusted Forecast")

    st.line_chart(
        forecast.set_index("ds")[["yhat", "adjusted"]]
    )

# ======================================================
# Customer Segmentation
# ======================================================

elif page == "Customer Segmentation":

    st.header("Customer Segmentation")

    fig = px.scatter_3d(
        rfm,
        x="Recency",
        y="Frequency",
        z="Monetary",
        color="Segment"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Cluster Summary")

    st.dataframe(

        rfm.groupby("Segment")[

            ["Recency", "Frequency", "Monetary"]

        ].mean().round(2)

    )

# ======================================================
# Churn Risk
# ======================================================

elif page == "Churn Risk":

    st.header("Churn Risk Customers")

    if "Churned" not in rfm.columns:

        st.error("Churned column not found!")

        st.stop()

    at_risk = rfm[rfm["Churned"] == 1]

    at_risk = at_risk.sort_values(
        "Monetary",
        ascending=False
    )

    st.dataframe(at_risk.head(50))

    st.download_button(
        "Download CSV",
        at_risk.to_csv(index=False),
        "at_risk_customers.csv",
        mime="text/csv"
    )

# ======================================================
# Inventory
# ======================================================

elif page == "Inventory":

    st.header("Inventory Recommendation")

    forecast_demand = st.number_input(

        "Average Daily Demand",

        value=50.0

    )

    lead_time = st.slider(

        "Lead Time (Days)",

        1,

        30,

        7

    )

    import numpy as np

def recommend_reorder(
    forecast_demand,
    lead_time_days=7,
    safety_stock_factor=1.65,
    demand_std=None
):

    lead_time_demand = forecast_demand * lead_time_days

    if demand_std is None:
        demand_std = forecast_demand * 0.3

    safety_stock = (
        safety_stock_factor *
        demand_std *
        np.sqrt(lead_time_days)
    )

    reorder_point = lead_time_demand + safety_stock

    return {
        "lead_time_demand": round(lead_time_demand,2),
        "safety_stock": round(safety_stock,2),
        "reorder_point": round(reorder_point,2)
    }

    result = recommend_reorder(

        forecast_demand,

        lead_time

    )

    st.json(result)