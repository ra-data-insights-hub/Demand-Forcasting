# ==========================================
# Import Library
# ==========================================

import pandas as pd

# ==========================================
# Load Weekly Google Trends
# ==========================================

trend_df = pd.read_csv(
    "data/raw/google_trends.csv"
)

# ==========================================
# Convert Date Column
# ==========================================

trend_df["Date"] = pd.to_datetime(
    trend_df["Date"]
)

# ==========================================
# Make Date Index
# ==========================================

trend_df = trend_df.set_index("Date")

# ==========================================
# Convert Weekly → Daily
# ==========================================

daily_trend = trend_df.resample("D").ffill()

# ==========================================
# Convert Index Back to Column
# ==========================================

daily_trend = daily_trend.reset_index()

# ==========================================
# Save New Dataset
# ==========================================

daily_trend.to_csv(
    "data/raw/google_trends_daily.csv",
    index=False
)

# ==========================================
# Output
# ==========================================

print(daily_trend.head(20))

print()

print("Rows :", len(daily_trend))

print()

print("Daily Google Trends Created Successfully")