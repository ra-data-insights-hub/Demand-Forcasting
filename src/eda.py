# ==========================================================
# Project : AI Retail Demand Forecasting
# File : eda.py
# Purpose : Exploratory Data Analysis
# ==========================================================

# ==========================================================
# Import Libraries
# ==========================================================

import pandas as pd
import matplotlib.pyplot as plt

# ==========================================================
# Load Dataset
# ==========================================================

print("="*60)
print("Loading Dataset...")
print("="*60)

df = pd.read_csv(
    "data/processed/featured_dataset.csv"
)

# Convert Date

df["Date"] = pd.to_datetime(df["Date"])

# ==========================================================
# Basic Information
# ==========================================================

print("\nDataset Shape")

print(df.shape)

print("\nColumns")

print(df.columns.tolist())

print("\nData Types")

print(df.dtypes)

print("\nMissing Values")

print(df.isnull().sum())

print("\nDuplicate Rows")

print(df.duplicated().sum())

print("\nStatistics")

print(df.describe(include="all"))

# ==========================================================
# Sales Distribution
# ==========================================================

plt.figure(figsize=(8,5))

plt.hist(df["Units Sold"], bins=30)

plt.title("Distribution of Units Sold")

plt.xlabel("Units Sold")

plt.ylabel("Frequency")

plt.savefig(
    "reports/figures/sales_distribution.png"
)

plt.close()

print("Sales Distribution Saved")

# ==========================================================
# Product Wise Sales
# ==========================================================

product_sales = (

    df.groupby("Product")["Units Sold"]

      .sum()

      .sort_values()

)

plt.figure(figsize=(10,6))

product_sales.plot(kind="bar")

plt.title("Total Units Sold by Product")

plt.xlabel("Product")

plt.ylabel("Units Sold")

plt.tight_layout()

plt.savefig(
    "reports/figures/product_sales.png"
)

plt.close()

print("Product Sales Graph Saved")

store_sales = (

    df.groupby("Store")["Sales"]

      .sum()

)

plt.figure(figsize=(8,5))

store_sales.plot(kind="bar")

plt.title("Store Wise Sales")

plt.ylabel("Sales")

plt.tight_layout()

plt.savefig(
    "reports/figures/store_sales.png"
)

plt.close()

print("Store Sales Saved")

monthly_sales = (

    df.groupby("Month")["Sales"]

      .sum()

)

plt.figure(figsize=(10,5))

monthly_sales.plot(marker="o")

plt.title("Monthly Sales Trend")

plt.xlabel("Month")

plt.ylabel("Sales")

plt.grid(True)

plt.savefig(
    "reports/figures/monthly_sales.png"
)

plt.close()

print("Monthly Sales Saved")

promotion = (

    df.groupby("Promotion")["Units Sold"]

      .mean()

)

plt.figure(figsize=(6,5))

promotion.plot(kind="bar")

plt.title("Promotion vs Units Sold")

plt.ylabel("Average Units Sold")

plt.tight_layout()

plt.savefig(
    "reports/figures/promotion.png"
)

plt.close()

print("Promotion Graph Saved")


holiday = (

    df.groupby("Is_Holiday")["Units Sold"]

      .mean()

)

plt.figure(figsize=(6,5))

holiday.plot(kind="bar")

plt.title("Holiday vs Average Units Sold")

plt.ylabel("Average Units Sold")

plt.tight_layout()

plt.savefig(
    "reports/figures/holiday.png"
)

plt.close()

print("Holiday Graph Saved")

plt.figure(figsize=(8,5))

plt.scatter(

    df["Temperature"],

    df["Units Sold"],

    alpha=0.3

)

plt.title("Temperature vs Units Sold")

plt.xlabel("Temperature")

plt.ylabel("Units Sold")

plt.savefig(
    "reports/figures/temperature_sales.png"
)

plt.close()

print("Temperature Graph Saved")

plt.figure(figsize=(8,5))

plt.scatter(

    df["Rainfall"],

    df["Units Sold"],

    alpha=0.3

)

plt.title("Rainfall vs Units Sold")

plt.xlabel("Rainfall")

plt.ylabel("Units Sold")

plt.savefig(
    "reports/figures/rainfall_sales.png"
)

plt.close()

print("Rainfall Graph Saved")

plt.figure(figsize=(8,5))

plt.scatter(

    df["Search_Interest"],

    df["Units Sold"],

    alpha=0.3

)

plt.title("Google Trends vs Units Sold")

plt.xlabel("Search Interest")

plt.ylabel("Units Sold")

plt.savefig(
    "reports/figures/google_trends.png"
)

plt.close()

print("Google Trends Graph Saved")

# ==========================================================
# Correlation Matrix
# ==========================================================

numeric_df = df.select_dtypes(include=["number"])

correlation = numeric_df.corr()

plt.figure(figsize=(12,10))

plt.imshow(correlation)

plt.colorbar()

plt.xticks(

    range(len(correlation.columns)),

    correlation.columns,

    rotation=90

)

plt.yticks(

    range(len(correlation.columns)),

    correlation.columns

)

plt.tight_layout()

plt.savefig(
    "reports/figures/correlation_matrix.png"
)

plt.close()

print("Correlation Matrix Saved")


