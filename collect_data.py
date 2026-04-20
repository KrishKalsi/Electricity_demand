import pandas as pd
import requests
import time

# =============================================================
# ELECTRICITY DEMAND & WEATHER DATASET — GERMANY
# =============================================================
# Data Sources:
#   1. Electricity: Open Power System Data (OPSD) platform
#      https://data.open-power-system-data.org
#   2. Weather: Open-Meteo Historical Weather API
#      https://open-meteo.com
# =============================================================

# =========================
# 1. LOAD ELECTRICITY DATA FROM OPSD
# =========================
print("Downloading electricity data from OPSD...")
print("(This is a large file, may take a few minutes)\n")

opsd_url = (
    "https://data.open-power-system-data.org/time_series/"
    "2018-06-30/time_series_60min_singleindex.csv"
)

# Download hourly dataset — only the columns we need
df_all = pd.read_csv(
    opsd_url,
    index_col='utc_timestamp',
    parse_dates=True,
    low_memory=False,
    usecols=['utc_timestamp', 'DE_load_entsoe_power_statistics']
)

# Rename column
df_all.columns = ['load_mw']

# Aggregate hourly MW to daily GWh (sum MWh / 1000)
df_daily = df_all.resample('D').sum(min_count=24) / 1000
df_daily = df_daily.dropna()
df_daily = df_daily.reset_index()
df_daily.columns = ['date', 'demand']
df_daily['date'] = pd.to_datetime(df_daily['date']).dt.date
df_daily['date'] = pd.to_datetime(df_daily['date'])

power_df = df_daily.copy()

print("Electricity Data:")
print(power_df.head())

# =========================
# 2. FETCH WEATHER DATA (Open-Meteo)
# =========================
print("\nFetching weather data from Open-Meteo API...")

weather_url = (
    "https://archive-api.open-meteo.com/v1/archive?"
    "latitude=52.52&longitude=13.41"
    "&start_date=2010-01-01"
    "&end_date=2025-12-31"
    "&daily=temperature_2m_mean,precipitation_sum,windspeed_10m_max"
    "&timezone=auto"
)

response = requests.get(weather_url)
weather_data = response.json()

weather_df = pd.DataFrame({
    'date': weather_data['daily']['time'],
    'temperature': weather_data['daily']['temperature_2m_mean'],
    'precipitation': weather_data['daily']['precipitation_sum'],
    'wind_speed': weather_data['daily']['windspeed_10m_max']
})

weather_df['date'] = pd.to_datetime(weather_df['date'])

print("\nWeather Data:")
print(weather_df.head())

# =========================
# 3. MERGE DATASETS
# =========================
df = pd.merge(power_df, weather_df, on='date')

print("\nMerged Data:")
print(df.head())
print("\nShape:", df.shape)

# =========================
# 4. FEATURE ENGINEERING
# =========================
df['month'] = df['date'].dt.month
df['day_of_week'] = df['date'].dt.dayofweek

# Peak vs off-peak (simple classification)
df['is_peak'] = df['day_of_week'].apply(lambda x: 1 if x < 5 else 0)

# =========================
# 5. SAVE DATASET
# =========================
df.to_csv("electricity_weather_data.csv", index=False)

print("\nDataset saved as electricity_weather_data.csv")
