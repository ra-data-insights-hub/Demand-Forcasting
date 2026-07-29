# ==========================================================
# Project : AI-Based Retail Demand Forecasting
# File    : merge_data.py
# Purpose : Merge All Datasets
# ==========================================================

# ==========================================================
# Import Library
# ==========================================================

import pandas as pd

# ==========================================================
# Load Sales Dataset
# ==========================================================

sales_df = pd.read_csv(
    "data/raw/synthetic_sales_data.csv"
)

# ==========================================================
# Load Weather Dataset
# ==========================================================

weather_df = pd.read_csv(
    "data/raw/weather_data.csv"
)

# ==========================================================
# Load Holiday Dataset
# ==========================================================

holiday_df = pd.read_csv(
    "data/raw/holidays_data.csv"
)

# ==========================================================
# Load Google Trends Dataset
# ==========================================================

trend_df = pd.read_csv(
    "data/raw/google_trends_daily.csv"
)

# ==========================================================
# Load Festival Dataset
# ==========================================================

festival_df = pd.read_csv(
    "data/raw/festival_data.csv"
)

# ==========================================================
# Convert Date Columns
# ==========================================================

sales_df["Date"] = pd.to_datetime(sales_df["Date"])

weather_df["Date"] = pd.to_datetime(weather_df["Date"])

holiday_df["Date"] = pd.to_datetime(holiday_df["Date"])

trend_df["Date"] = pd.to_datetime(trend_df["Date"])

festival_df["Date"] = pd.to_datetime(festival_df["Date"])

# ==========================================================
# Merge Weather
# ==========================================================

final_df = sales_df.merge(

    weather_df,

    on="Date",

    how="left"

)

# ==========================================================
# Merge Holidays
# ==========================================================

final_df = final_df.merge(

    holiday_df,

    on="Date",

    how="left"

)

# ==========================================================
# Merge Google Trends
# ==========================================================

final_df = final_df.merge(

    trend_df,

    on="Date",

    how="left"

)

# ==========================================================
# Merge Festival Dataset
# ==========================================================

final_df = final_df.merge(

    festival_df,

    on="Date",

    how="left"

)

# ==========================================================
# Fill Missing Values
# ==========================================================

# Holiday

final_df["Is_Holiday"] = final_df["Is_Holiday"].fillna(0)

final_df["Holiday_Name"] = final_df["Holiday_Name"].fillna("No Holiday")

# Festival

final_df["Is_Festival"] = final_df["Is_Festival"].fillna("No")

final_df["Festival_Name"] = final_df["Festival_Name"].fillna("No Festival")

# Google Trends

final_df["Search_Interest"] = final_df["Search_Interest"].fillna(

    final_df["Search_Interest"].median()

)

# ==========================================================
# Weather Missing Values
# ==========================================================

final_df["Temperature"] = final_df["Temperature"].fillna(

    final_df["Temperature"].mean()

)

final_df["Rainfall"] = final_df["Rainfall"].fillna(0)

# ==========================================================
# Save Final Dataset
# ==========================================================

final_df.to_csv(

    "data/processed/final_dataset.csv",

    index=False

)

# ==========================================================
# Output
# ==========================================================

print("\nFinal Dataset Created Successfully\n")

print(final_df.head())

print()

print("Shape :", final_df.shape)

print()

print("Columns")

print(final_df.columns.tolist())

print()

print("Saved File")

print("data/processed/final_dataset.csv")