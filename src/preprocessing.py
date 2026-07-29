# ==========================================================
# Project : AI-Based Retail Demand Forecasting
# File    : preprocessing.py
# Purpose : Prepare Dataset for Machine Learning
# ==========================================================

# ==========================================================
# Import Libraries
# ==========================================================

import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# ==========================================================
# Create Models Folder
# ==========================================================

os.makedirs("models", exist_ok=True)

# ==========================================================
# Load Dataset
# ==========================================================

print("=" * 60)
print("Loading Featured Dataset...")
print("=" * 60)

df = pd.read_csv(
    "data/processed/featured_dataset.csv"
)

print("\nDataset Loaded Successfully")
print("\nShape :", df.shape)

# ==========================================================
# Convert Date Column
# ==========================================================

df["Date"] = pd.to_datetime(df["Date"])

# ==========================================================
# Remove Date Column
# ==========================================================

df = df.drop(columns=["Date"])

# ==========================================================
# Categorical Columns
# ==========================================================

categorical_columns = [

    "Store",

    "Product",

    "Promotion",

    "Holiday_Name",

    "Day_Of_Week",

    "Month_Name",

    "Is_Festival",

    "Festival_Name",

    "Rain_Category",

    "Temperature_Category"

]

# ==========================================================
# Encode & Save Encoder
# ==========================================================

print()
print("=" * 60)
print("Encoding Categorical Columns")
print("=" * 60)

encoders = {}

for column in categorical_columns:

    encoder = LabelEncoder()

    df[column] = encoder.fit_transform(df[column])

    encoders[column] = encoder

    joblib.dump(
        encoder,
        f"models/{column}_encoder.pkl"
    )

    print(f"{column} Encoded Successfully")

# ==========================================================
# Target Variable
# ==========================================================

target = "Sales"

# ==========================================================
# Features & Target
# ==========================================================

X = df.drop(columns=[target])

y = df[target]

print()
print("=" * 60)

print("Feature Matrix Shape :", X.shape)

print("Target Shape :", y.shape)

# ==========================================================
# Train Test Split
# ==========================================================

print()
print("=" * 60)
print("Splitting Dataset")
print("=" * 60)

X_train, X_test, y_train, y_test = train_test_split(

    X,

    y,

    test_size=0.20,

    random_state=42,

    shuffle=True

)

print()

print("Training Data :", X_train.shape)

print("Testing Data :", X_test.shape)

# ==========================================================
# Save Dataset
# ==========================================================

X_train.to_csv(
    "data/processed/X_train.csv",
    index=False
)

X_test.to_csv(
    "data/processed/X_test.csv",
    index=False
)

y_train.to_csv(
    "data/processed/y_train.csv",
    index=False
)

y_test.to_csv(
    "data/processed/y_test.csv",
    index=False
)

# ==========================================================
# Final Output
# ==========================================================

print()
print("=" * 60)
print("Preprocessing Completed Successfully")
print("=" * 60)

print("\nFiles Created")

print("\ndata/processed/X_train.csv")
print("data/processed/X_test.csv")
print("data/processed/y_train.csv")
print("data/processed/y_test.csv")

print("\nSaved Encoders")

for column in categorical_columns:

    print(f"models/{column}_encoder.pkl")