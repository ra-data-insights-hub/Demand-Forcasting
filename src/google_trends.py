# ==========================================
# Import Required Libraries
# ==========================================

import pandas as pd
from pytrends.request import TrendReq

# ==========================================
# Connect to Google Trends
# ==========================================

pytrends = TrendReq(hl='en-US', tz=330)

# ==========================================
# Product Keyword
# ==========================================

keyword = ["Laptop"]

# ==========================================
# Download Google Trends Data
# ==========================================

pytrends.build_payload(
    kw_list=keyword,
    timeframe='2024-01-01 2026-06-30',
    geo='IN'
)

# ==========================================
# Get Interest Over Time
# ==========================================

trend_df = pytrends.interest_over_time()

# ==========================================
# Remove 'isPartial' Column
# ==========================================

if 'isPartial' in trend_df.columns:
    trend_df = trend_df.drop(columns=['isPartial'])

# ==========================================
# Reset Index
# ==========================================

trend_df.reset_index(inplace=True)

# ==========================================
# Rename Columns
# ==========================================

trend_df.columns = [
    "Date",
    "Search_Interest"
]

# ==========================================
# Save CSV
# ==========================================

trend_df.to_csv(
    "data/raw/google_trends.csv",
    index=False
)

# ==========================================
# Display Output
# ==========================================

print(trend_df.head())

print()

print("Rows :", len(trend_df))

print()

print("google_trends.csv created successfully.")