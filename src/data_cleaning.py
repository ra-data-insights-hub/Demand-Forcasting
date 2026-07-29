# ==========================================================
# Project : AI-Based Retail Demand Forecasting
# File    : data_cleaning.py
# Purpose : Clean Final Dataset
# ==========================================================

# ==========================================================
# Import Required Libraries
# ==========================================================

import pandas as pd

# ==========================================================
# Load Dataset
# ==========================================================

df = pd.read_csv("data/processed/final_dataset.csv")

print("=" * 60)
print("Dataset Loaded Successfully")
print("=" * 60)

# ==========================================================
# Convert Date Column to Datetime
# ==========================================================

df["Date"] = pd.to_datetime(df["Date"])

# ==========================================================
# Dataset Information
# ==========================================================

print("\nShape of Dataset")
print(df.shape)

print("\nFirst Five Rows")
print(df.head())

print("\nData Types")
print(df.dtypes)

# ==========================================================
# Missing Values Before Cleaning
# ==========================================================

print("\n")
print("=" * 60)
print("Missing Values Before Cleaning")
print("=" * 60)

print(df.isnull().sum())

# ==========================================================
# Fill Missing Holiday Values
# ==========================================================

# Holiday Name
df["Holiday_Name"] = df["Holiday_Name"].fillna("No Holiday")

# Holiday Flag
df["Is_Holiday"] = df["Is_Holiday"].fillna(0)

# Day Name
df["Day_Of_Week"] = df["Day_Of_Week"].fillna(
    df["Date"].dt.day_name()
)

# Month Number
df["Month"] = df["Month"].fillna(
    df["Date"].dt.month
)

# Month Name
df["Month_Name"] = df["Month_Name"].fillna(
    df["Date"].dt.month_name()
)

# Quarter
df["Quarter"] = df["Quarter"].fillna(
    df["Date"].dt.quarter
)

# Year
df["Year"] = df["Year"].fillna(
    df["Date"].dt.year
)

# Weekend
df["Weekend"] = df["Weekend"].fillna(
    (df["Date"].dt.weekday >= 5).astype(int)
)

# Festival Columns
df["Festival_Name"] = df["Festival_Name"].fillna("No Festival")

df["Is_Festival"] = df["Is_Festival"].fillna("No")

# Search Interest
df["Search_Interest"] = df["Search_Interest"].fillna(
    df["Search_Interest"].median()
)

# Temperature
df["Temperature"] = df["Temperature"].fillna(
    df["Temperature"].mean()
)

# Rainfall
df["Rainfall"] = df["Rainfall"].fillna(
    df["Rainfall"].mean()
)

# ==========================================================
# Missing Values After Cleaning
# ==========================================================

print("\n")
print("=" * 60)
print("Missing Values After Cleaning")
print("=" * 60)

print(df.isnull().sum())

# ==========================================================
# Duplicate Rows
# ==========================================================

duplicates = df.duplicated().sum()

print("\nDuplicate Rows :", duplicates)

# Remove Duplicates
df = df.drop_duplicates()

# ==========================================================
# Unique Values
# ==========================================================

print("\nStore Names")
print(df["Store"].unique())

print("\nProducts")
print(df["Product"].unique())

print("\nPromotion")
print(df["Promotion"].unique())

# ==========================================================
# Statistical Summary
# ==========================================================

print("\n")
print("=" * 60)
print("Statistics")
print("=" * 60)

print(df.describe(include="all"))

# ==========================================================
# Save Clean Dataset
# ==========================================================

df.to_csv(
    "data/processed/clean_dataset.csv",
    index=False
)

# ==========================================================
# Final Output
# ==========================================================

print("\n")
print("=" * 60)
print("Data Cleaning Completed Successfully")
print("=" * 60)

print("Clean Dataset Saved At")

print("data/processed/clean_dataset.csv")

print("\nFinal Dataset Shape :")

print(df.shape)

print("\nTotal Missing Values Remaining :")

print(df.isnull().sum().sum())