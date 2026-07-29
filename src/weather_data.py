# ==========================================
# Import Required Libraries
# ==========================================

import pandas as pd
import requests

# ==========================================
# Location Details
# ==========================================

latitude = 18.5204
longitude = 73.8567

# ==========================================
# API URL
# ==========================================

url = (
    "https://archive-api.open-meteo.com/v1/archive?"
    "latitude=18.5204"
    "&longitude=73.8567"
    "&start_date=2024-01-01"
    "&end_date=2026-06-30"
    "&daily=temperature_2m_mean,precipitation_sum"
    "&timezone=Asia%2FKolkata"
)

# ==========================================
# Request Data from API
# ==========================================

response = requests.get(url)

# ==========================================
# Convert JSON into Python Dictionary
# ==========================================

data = response.json()

# ==========================================
# Daily Weather Data
# ==========================================

daily = data["daily"]

# ==========================================
# Create DataFrame
# ==========================================

weather_df = pd.DataFrame({

    "Date": daily["time"],

    "Temperature": daily["temperature_2m_mean"],

    "Rainfall": daily["precipitation_sum"]

})

# ==========================================
# Save CSV
# ==========================================

weather_df.to_csv(
    "data/raw/weather_data.csv",
    index=False
)

print(weather_df.head())

print()

print("Rows :", len(weather_df))