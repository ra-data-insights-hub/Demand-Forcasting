# ==========================================================
# Project : AI-Based Retail Demand Forecasting
# File    : predict.py
# Purpose : Predict Sales using Best XGBoost Model
# ==========================================================

# ==========================================================
# Import Libraries
# ==========================================================

import pandas as pd
import joblib

# ==========================================================
# Load Best Model
# ==========================================================

print("=" * 60)
print("Loading Best Model...")
print("=" * 60)

model = joblib.load("models/best_xgboost.pkl")

print("Model Loaded Successfully")

# ==========================================================
# Load Test Dataset
# ==========================================================

print("\nLoading Test Dataset...")

X_test = pd.read_csv("data/processed/X_test.csv")
y_test = pd.read_csv("data/processed/y_test.csv").squeeze()

print("Test Dataset Loaded Successfully")

print("\nX Test Shape :", X_test.shape)
print("Y Test Shape :", y_test.shape)

# ==========================================================
# Predict Sales
# ==========================================================

print("\nPredicting Sales...")

predictions = model.predict(X_test)

print("Prediction Completed Successfully")

# ==========================================================
# Create Result DataFrame
# ==========================================================

prediction_df = pd.DataFrame({

    "Actual_Sales": y_test,

    "Predicted_Sales": predictions

})

prediction_df["Error"] = (
    prediction_df["Actual_Sales"]
    - prediction_df["Predicted_Sales"]
)

prediction_df["Absolute_Error"] = (
    prediction_df["Error"].abs()
)

# ==========================================================
# Display Sample Predictions
# ==========================================================

print("\n")
print("=" * 60)
print("Sample Predictions")
print("=" * 60)

print(prediction_df.head(10))

# ==========================================================
# Save Prediction File
# ==========================================================

prediction_df.to_csv(

    "reports/final_predictions.csv",

    index=False

)

# ==========================================================
# Finish
# ==========================================================

print("\n")
print("=" * 60)
print("Prediction Completed Successfully")
print("=" * 60)

print()

print("Total Predictions :", len(prediction_df))

print()

print("Prediction File Saved At")

print("reports/final_predictions.csv")