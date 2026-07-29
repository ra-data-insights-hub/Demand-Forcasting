# ==========================================================
# Project : AI-Based Retail Demand Forecasting
# File    : holidays_data.py
# Purpose : Generate Indian Holiday Dataset
# ==========================================================

# ==========================================================
# Import Libraries
# ==========================================================

import pandas as pd
import holidays

# ==========================================================
# Create India Holiday Calendar
# ==========================================================

india_holidays = holidays.country_holidays(
    "IN",
    years=[2024, 2025, 2026]
)

# ==========================================================
# Empty List
# ==========================================================

holiday_records = []

# ==========================================================
# Read Every Holiday
# ==========================================================

for holiday_date, holiday_name in india_holidays.items():

    date = pd.to_datetime(holiday_date)

    holiday_records.append({

        "Date": date.strftime("%Y-%m-%d"),

        "Holiday_Name": holiday_name,

        "Is_Holiday": 1,

        "Day_Of_Week": date.day_name(),

        "Month": date.month,

        "Month_Name": date.strftime("%B"),

        "Quarter": date.quarter,

        "Year": date.year,

        "Weekend": 1 if date.weekday() >= 5 else 0

    })

# ==========================================================
# Create DataFrame
# ==========================================================

holiday_df = pd.DataFrame(holiday_records)

# ==========================================================
# Sort Data
# ==========================================================

holiday_df = holiday_df.sort_values("Date")

holiday_df.reset_index(drop=True, inplace=True)

# ==========================================================
# Save CSV
# ==========================================================

holiday_df.to_csv(
    "data/raw/holidays_data.csv",
    index=False
)

# ==========================================================
# Output
# ==========================================================

print("\nHoliday Dataset Created Successfully\n")

print(holiday_df.head(10))

print("\n")

print("Shape :", holiday_df.shape)

print("\nColumns")

print(holiday_df.columns.tolist())

print("\nCSV Saved At")

print("data/raw/holidays_data.csv")