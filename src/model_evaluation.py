# ==========================================================
# Project : AI-Based Retail Demand Forecasting
# File    : model_evaluation.py
# Purpose : Evaluate the Best Machine Learning Model
# ==========================================================

# ==========================================================
# Import Libraries
# ==========================================================

import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==========================================================
# Create Figures Folder
# ==========================================================

os.makedirs("reports/figures", exist_ok=True)

# ==========================================================
# Load Test Dataset
# ==========================================================

print("="*60)
print("Loading Test Dataset...")
print("="*60)

X_test = pd.read_csv("data/processed/X_test.csv")
y_test = pd.read_csv("data/processed/y_test.csv").squeeze()

print("X Test Shape :", X_test.shape)
print("Y Test Shape :", y_test.shape)

# ==========================================================
# Load Trained XGBoost Model
# ==========================================================

print("\nLoading Trained Model...")

model = joblib.load("models/xgboost.pkl")

print("Model Loaded Successfully")

# ==========================================================
# Make Predictions
# ==========================================================

print("\nPredicting Sales...")

predictions = model.predict(X_test)

print("Prediction Completed")

# ==========================================================
# Evaluation Metrics
# ==========================================================

mae = mean_absolute_error(y_test, predictions)

mse = mean_squared_error(y_test, predictions)

rmse = mse ** 0.5

r2 = r2_score(y_test, predictions)

print("\n")
print("="*60)
print("Model Evaluation Metrics")
print("="*60)

print("MAE :", round(mae,2))
print("MSE :", round(mse,2))
print("RMSE :", round(rmse,2))
print("R2 Score :", round(r2,4))

# ==========================================================
# Save Metrics
# ==========================================================

metrics_df = pd.DataFrame({

    "Metric":[
        "MAE",
        "MSE",
        "RMSE",
        "R2 Score"
    ],

    "Value":[
        mae,
        mse,
        rmse,
        r2
    ]

})

metrics_df.to_csv(
    "reports/model_evaluation.csv",
    index=False
)

# ==========================================================
# Actual vs Predicted Plot
# ==========================================================

plt.figure(figsize=(8,6))

plt.scatter(
    y_test,
    predictions,
    alpha=0.5
)

plt.xlabel("Actual Sales")

plt.ylabel("Predicted Sales")

plt.title("Actual vs Predicted Sales")

plt.savefig(
    "reports/figures/actual_vs_predicted.png"
)

plt.close()

# ==========================================================
# Residual Plot
# ==========================================================

residuals = y_test - predictions

plt.figure(figsize=(8,6))

plt.scatter(
    predictions,
    residuals,
    alpha=0.5
)

plt.axhline(
    y=0,
    linestyle="--"
)

plt.xlabel("Predicted Sales")

plt.ylabel("Residuals")

plt.title("Residual Plot")

plt.savefig(
    "reports/figures/residual_plot.png"
)

plt.close()

# ==========================================================
# Feature Importance
# ==========================================================

importance = model.feature_importances_

feature_names = X_test.columns

importance_df = pd.DataFrame({

    "Feature":feature_names,

    "Importance":importance

})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

importance_df.to_csv(
    "reports/feature_importance.csv",
    index=False
)

plt.figure(figsize=(10,8))

plt.barh(

    importance_df["Feature"][:15],

    importance_df["Importance"][:15]

)

plt.xlabel("Importance")

plt.ylabel("Feature")

plt.title("Top 15 Important Features")

plt.gca().invert_yaxis()

plt.tight_layout()

plt.savefig(
    "reports/figures/feature_importance.png"
)

plt.close()

# ==========================================================
# Prediction File
# ==========================================================

prediction_df = pd.DataFrame({

    "Actual Sales":y_test,

    "Predicted Sales":predictions,

    "Residual":residuals

})

prediction_df.to_csv(

    "reports/predictions.csv",

    index=False

)

# ==========================================================
# Finish
# ==========================================================

print("\n")
print("="*60)

print("Model Evaluation Completed Successfully")

print("="*60)

print("\nFiles Created")

print()

print("reports/model_evaluation.csv")

print("reports/predictions.csv")

print("reports/feature_importance.csv")

print()

print("Figures")

print()

print("reports/figures/actual_vs_predicted.png")

print("reports/figures/residual_plot.png")

print("reports/figures/feature_importance.png")

print()

print("Best Model R2 Score :", round(r2,4))