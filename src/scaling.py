# ==========================================================
# Project : AI-Based Retail Demand Forecasting
# File    : scaling.py
# Purpose : Scale Features for Linear Regression
# ==========================================================

# ==========================================================
# Import Libraries
# ==========================================================

import pandas as pd
import joblib

from sklearn.preprocessing import StandardScaler

# ==========================================================
# Load Training and Testing Data
# ==========================================================

print("=" * 60)
print("Loading Training and Testing Dataset...")
print("=" * 60)

X_train = pd.read_csv("data/processed/X_train.csv")
X_test = pd.read_csv("data/processed/X_test.csv")

print("\nDatasets Loaded Successfully")

print("\nTraining Shape :", X_train.shape)
print("Testing Shape  :", X_test.shape)

# ==========================================================
# Create StandardScaler Object
# ==========================================================

print("\n" + "=" * 60)
print("Applying StandardScaler...")
print("=" * 60)

scaler = StandardScaler()

# ==========================================================
# Fit on Training Data
# ==========================================================

X_train_scaled = scaler.fit_transform(X_train)

# ==========================================================
# Transform Test Data
# ==========================================================

X_test_scaled = scaler.transform(X_test)

# ==========================================================
# Convert Back to DataFrame
# ==========================================================

X_train_scaled = pd.DataFrame(
    X_train_scaled,
    columns=X_train.columns
)

X_test_scaled = pd.DataFrame(
    X_test_scaled,
    columns=X_test.columns
)

# ==========================================================
# Save Scaled Dataset
# ==========================================================

print("\nSaving Scaled Dataset...")

X_train_scaled.to_csv(
    "data/processed/X_train_scaled.csv",
    index=False
)

X_test_scaled.to_csv(
    "data/processed/X_test_scaled.csv",
    index=False
)

# ==========================================================
# Save Scaler
# ==========================================================

joblib.dump(
    scaler,
    "models/scaler.pkl"
)

# ==========================================================
# Output
# ==========================================================

print("\n" + "=" * 60)
print("Scaling Completed Successfully")
print("=" * 60)

print("\nFiles Created")

print("\n1. data/processed/X_train_scaled.csv")

print("2. data/processed/X_test_scaled.csv")

print("3. models/scaler.pkl")

print("\nTraining Shape :", X_train_scaled.shape)

print("Testing Shape  :", X_test_scaled.shape)

print("\nReady for Linear Regression Model")