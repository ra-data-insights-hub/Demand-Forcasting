# ==========================================================
# Project : AI-Based Retail Demand Forecasting
# File    : train_model.py
# Purpose : Train Multiple Machine Learning Models
# ==========================================================

# ==========================================================
# Import Libraries
# ==========================================================

import pandas as pd
import joblib

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==========================================================
# Load Scaled Dataset (For Linear Regression)
# ==========================================================

print("=" * 60)
print("Loading Scaled Dataset...")
print("=" * 60)

X_train_scaled = pd.read_csv("data/processed/X_train_scaled.csv")
X_test_scaled = pd.read_csv("data/processed/X_test_scaled.csv")

# ==========================================================
# Load Original Dataset
# ==========================================================

print("\nLoading Original Dataset...")

X_train = pd.read_csv("data/processed/X_train.csv")
X_test = pd.read_csv("data/processed/X_test.csv")

# ==========================================================
# Load Target
# ==========================================================

y_train = pd.read_csv("data/processed/y_train.csv").squeeze()
y_test = pd.read_csv("data/processed/y_test.csv").squeeze()

print("\nDatasets Loaded Successfully")

# ==========================================================
# Empty Result List
# ==========================================================

results = []

# ==========================================================
# Function to Train Model
# ==========================================================

def evaluate_model(model_name, model, Xtrain, Xtest):

    print("\n" + "=" * 60)
    print(f"Training : {model_name}")
    print("=" * 60)

    # Train
    model.fit(Xtrain, y_train)

    # Prediction
    prediction = model.predict(Xtest)

    # Metrics
    mae = mean_absolute_error(y_test, prediction)

    mse = mean_squared_error(y_test, prediction)

    rmse = mse ** 0.5

    r2 = r2_score(y_test, prediction)

    # Print Metrics
    print("MAE :", round(mae,4))
    print("MSE :", round(mse,4))
    print("RMSE :", round(rmse,4))
    print("R2 Score :", round(r2,4))

    # Save Model
    filename = model_name.lower().replace(" ", "_") + ".pkl"

    joblib.dump(
        model,
        "models/" + filename
    )

    print("Model Saved :", filename)

    # Store Results
    results.append([
        model_name,
        mae,
        mse,
        rmse,
        r2
    ])

# ==========================================================
# Linear Regression
# Uses Scaled Dataset
# ==========================================================

linear_model = LinearRegression()

evaluate_model(
    "Linear Regression",
    linear_model,
    X_train_scaled,
    X_test_scaled
)

# ==========================================================
# Decision Tree
# Uses Original Dataset
# ==========================================================

decision_tree = DecisionTreeRegressor(
    random_state=42
)

evaluate_model(
    "Decision Tree",
    decision_tree,
    X_train,
    X_test
)

# ==========================================================
# Random Forest
# Uses Original Dataset
# ==========================================================

random_forest = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

evaluate_model(
    "Random Forest",
    random_forest,
    X_train,
    X_test
)

# ==========================================================
# XGBoost
# Uses Original Dataset
# ==========================================================

xgb_model = XGBRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=6,
    random_state=42
)

evaluate_model(
    "XGBoost",
    xgb_model,
    X_train,
    X_test
)

# ==========================================================
# Save Results
# ==========================================================

results_df = pd.DataFrame(

    results,

    columns=[
        "Model",
        "MAE",
        "MSE",
        "RMSE",
        "R2 Score"
    ]

)

results_df = results_df.sort_values(
    by="R2 Score",
    ascending=False
)

results_df.to_csv(
    "reports/model_results.csv",
    index=False
)

# ==========================================================
# Best Model
# ==========================================================

best_model = results_df.iloc[0]

print("\n" + "=" * 60)
print("Training Completed Successfully")
print("=" * 60)

print("\nModel Comparison")

print(results_df)

print("\nBest Model")

print(best_model)

print("\nResults Saved At")

print("reports/model_results.csv")

print("\nSaved Models")

print("models/linear_regression.pkl")
print("models/decision_tree.pkl")
print("models/random_forest.pkl")
print("models/xgboost.pkl")
