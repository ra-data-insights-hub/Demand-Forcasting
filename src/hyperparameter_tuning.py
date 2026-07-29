# ==========================================================
# Project : AI-Based Retail Demand Forecasting
# File    : hyperparameter_tuning.py
# Purpose : Hyperparameter Tuning using RandomizedSearchCV
# ==========================================================

# ==========================================================
# Import Libraries
# ==========================================================

import pandas as pd
import joblib

from xgboost import XGBRegressor

from sklearn.model_selection import RandomizedSearchCV

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==========================================================
# Load Dataset
# ==========================================================

print("=" * 60)
print("Loading Dataset...")
print("=" * 60)

X_train = pd.read_csv("data/processed/X_train.csv")
X_test = pd.read_csv("data/processed/X_test.csv")

y_train = pd.read_csv("data/processed/y_train.csv").squeeze()
y_test = pd.read_csv("data/processed/y_test.csv").squeeze()

print("Dataset Loaded Successfully")
print()

print("Training Shape :", X_train.shape)
print("Testing Shape  :", X_test.shape)

# ==========================================================
# Create Base Model
# ==========================================================

model = XGBRegressor(
    random_state=42
)

# ==========================================================
# Parameter Grid
# ==========================================================

param_grid = {

    "n_estimators": [100, 200, 300],

    "max_depth": [3, 5, 7, 9],

    "learning_rate": [0.01, 0.05, 0.1, 0.2],

    "subsample": [0.8, 1.0],

    "colsample_bytree": [0.8, 1.0]

}

# ==========================================================
# Randomized Search
# ==========================================================

print("\nStarting Hyperparameter Tuning...\n")

random_search = RandomizedSearchCV(

    estimator=model,

    param_distributions=param_grid,

    n_iter=10,

    scoring="r2",

    cv=3,

    verbose=2,

    random_state=42,

    n_jobs=-1

)

# ==========================================================
# Train Model
# ==========================================================

random_search.fit(
    X_train,
    y_train
)

print("\nHyperparameter Tuning Completed")

# ==========================================================
# Best Parameters
# ==========================================================

print("\nBest Parameters")

print(random_search.best_params_)

print()

print("Best Cross Validation Score")

print(round(random_search.best_score_, 4))

# ==========================================================
# Best Model
# ==========================================================

best_model = random_search.best_estimator_

# ==========================================================
# Prediction
# ==========================================================

predictions = best_model.predict(X_test)

# ==========================================================
# Evaluation
# ==========================================================

mae = mean_absolute_error(
    y_test,
    predictions
)

mse = mean_squared_error(
    y_test,
    predictions
)

rmse = mse ** 0.5

r2 = r2_score(
    y_test,
    predictions
)

print("\n")
print("=" * 60)

print("Evaluation on Test Dataset")

print("=" * 60)

print("MAE :", round(mae, 2))

print("MSE :", round(mse, 2))

print("RMSE :", round(rmse, 2))

print("R2 Score :", round(r2, 4))

# ==========================================================
# Save Best Model
# ==========================================================

joblib.dump(

    best_model,

    "models/best_xgboost.pkl"

)

# ==========================================================
# Save Best Parameters
# ==========================================================

best_parameters = pd.DataFrame(

    [random_search.best_params_]

)

best_parameters.to_csv(

    "reports/best_parameters.csv",

    index=False

)

# ==========================================================
# Finish
# ==========================================================

print("\n")
print("=" * 60)

print("Hyperparameter Tuning Completed Successfully")

print("=" * 60)

print()

print("Files Created")

print()

print("models/best_xgboost.pkl")

print("reports/best_parameters.csv")