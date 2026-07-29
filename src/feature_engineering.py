# ==========================================================
# Project : AI Retail Demand Forecasting
# File : feature_engineering.py
# Purpose : Create New Features for Machine Learning
# ==========================================================

# ==========================================================
# Import Libraries
# ==========================================================

import pandas as pd
import numpy as np

# ==========================================================
# Load Clean Dataset
# ==========================================================

print("=" * 60)
print("Loading Clean Dataset...")
print("=" * 60)

df = pd.read_csv(
    "data/processed/clean_dataset.csv"
)

# ==========================================================
# Convert Date into Datetime
# ==========================================================

df["Date"] = pd.to_datetime(df["Date"])

# ==========================================================
# Calendar Features
# ==========================================================

print("\nCreating Calendar Features...")

# Day of Month
df["Day"] = df["Date"].dt.day

# Week Number
df["Week"] = df["Date"].dt.isocalendar().week.astype(int)

# Day Number in Year
df["DayOfYear"] = df["Date"].dt.dayofyear

# Is Month Start
df["IsMonthStart"] = df["Date"].dt.is_month_start.astype(int)

# Is Month End
df["IsMonthEnd"] = df["Date"].dt.is_month_end.astype(int)

# ==========================================================
# Price Features
# ==========================================================

print("Creating Price Features...")

# Actual Selling Price
df["Final_Price"] = df["Price"] * (1 - df["Discount"])

# ==========================================================
# Inventory Features
# ==========================================================

print("Creating Inventory Features...")

df["Inventory_Ratio"] = (
    df["Inventory"] / df["Stock"]
)

# ==========================================================
# Sort Data
# ==========================================================

df = df.sort_values(
    ["Store", "Product", "Date"]
)

# ==========================================================
# Lag Features
# ==========================================================

print("Creating Lag Features...")

df["Sales_Lag_1"] = (
    df.groupby(["Store", "Product"])["Units Sold"]
      .shift(1)
)

df["Sales_Lag_7"] = (
    df.groupby(["Store", "Product"])["Units Sold"]
      .shift(7)
)

df["Sales_Lag_30"] = (
    df.groupby(["Store", "Product"])["Units Sold"]
      .shift(30)
)

# ==========================================================
# Rolling Mean Features
# ==========================================================

print("Creating Rolling Mean Features...")

df["Rolling_Mean_7"] = (
    df.groupby(["Store", "Product"])["Units Sold"]
      .transform(lambda x: x.shift(1).rolling(7).mean())
)

df["Rolling_Mean_30"] = (
    df.groupby(["Store", "Product"])["Units Sold"]
      .transform(lambda x: x.shift(1).rolling(30).mean())
)

# ==========================================================
# Rain Category
# ==========================================================

print("Creating Rain Category...")

df["Rain_Category"] = np.where(
    df["Rainfall"] == 0,
    "No Rain",
    np.where(
        df["Rainfall"] < 10,
        "Light Rain",
        np.where(
            df["Rainfall"] < 30,
            "Moderate Rain",
            "Heavy Rain"
        )
    )
)

# ==========================================================
# Temperature Category
# ==========================================================

print("Creating Temperature Category...")

df["Temperature_Category"] = np.where(
    df["Temperature"] < 20,
    "Cold",
    np.where(
        df["Temperature"] < 30,
        "Normal",
        "Hot"
    )
)

# ==========================================================
# Fill Lag Missing Values
# ==========================================================

print("Filling Missing Values...")

lag_columns = [
    "Sales_Lag_1",
    "Sales_Lag_7",
    "Sales_Lag_30",
    "Rolling_Mean_7",
    "Rolling_Mean_30"
]

df[lag_columns] = df[lag_columns].fillna(0)

# ==========================================================
# Save Dataset
# ==========================================================

df.to_csv(
    "data/processed/featured_dataset.csv",
    index=False
)

# ==========================================================
# Output
# ==========================================================

print("\n")
print("=" * 60)
print("Feature Engineering Completed Successfully")
print("=" * 60)

print("\nShape :", df.shape)

print("\nNew Columns Added:")

new_columns = [
    "Day",
    "Week",
    "DayOfYear",
    "IsMonthStart",
    "IsMonthEnd",
    "Final_Price",
    "Inventory_Ratio",
    "Sales_Lag_1",
    "Sales_Lag_7",
    "Sales_Lag_30",
    "Rolling_Mean_7",
    "Rolling_Mean_30",
    "Rain_Category",
    "Temperature_Category"
]

for column in new_columns:
    print(column)

print("\nDataset Saved At")
print("data/processed/featured_dataset.csv")