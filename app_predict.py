import numpy as np
import pandas as pd
import streamlit as st
import statsmodels.formula.api as smf

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Electricity Demand Predictor", layout="centered")

# ---------------------------------------------------------------------------
# Load data and fit model (cached — runs once)
# ---------------------------------------------------------------------------
@st.cache_data
def load_and_fit():
    df = pd.read_csv("electricity_weather_data.csv")
    df["date"] = pd.to_datetime(df["date"])
    df["year"] = df["date"].dt.year
    df = df[df["year"] <= 2017].reset_index(drop=True)

    model = smf.ols(
        formula="demand ~ temperature + C(day_of_week) + C(month) + C(year)",
        data=df,
    ).fit()

    return df, model


df, model = load_and_fit()

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("⚡ Electricity Demand Predictor")
st.markdown(
    "Enter the conditions below and the model will predict daily electricity demand.  \n"
    "Based on an OLS regression trained on German electricity data, "
    "R_square = 0.796."
)
st.divider()

# ---------------------------------------------------------------------------
# Input widgets
# ---------------------------------------------------------------------------
day_names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
month_names = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]

col1, col2 = st.columns(2)

with col1:
    temperature = st.slider(
        "Temperature (°C)",
        min_value=-20.0,
        max_value=35.0,
        value=10.0,
        step=0.5,
    )
    day_of_week_name = st.selectbox("Day of week", day_names)

with col2:
    month_name = st.selectbox("Month", month_names)
    year = st.selectbox("Year", list(range(2010, 2018)))

# Convert names to numeric values the model expects
day_of_week = day_names.index(day_of_week_name)
month = month_names.index(month_name) + 1

# ---------------------------------------------------------------------------
# Predict
# ---------------------------------------------------------------------------
input_df = pd.DataFrame({
    "temperature": [temperature],
    "day_of_week": [day_of_week],
    "month": [month],
    "year": [year],
})

prediction = model.predict(input_df)[0]

# ---------------------------------------------------------------------------
# Display result
# ---------------------------------------------------------------------------
st.divider()

st.markdown("### Predicted demand")
st.metric(
    label=f"{day_of_week_name}, {month_name} · {year} · {temperature}°C",
    value=f"{prediction:.0f} MW",
)

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.divider()
st.caption(
    "Model: demand ~ temperature + C(day_of_week) + C(month) + C(year) · "
    "R² = 0.796 · RMSE ≈ 75 MW · "
)
