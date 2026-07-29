# ==========================================================
# Project : AI-Based Retail Demand Forecasting
# File    : app.py
# Purpose : Flask Web Application
# ==========================================================

# ==========================================================
# Import Libraries
# ==========================================================

from flask import Flask, render_template, request

import pandas as pd

import joblib

import os

# ==========================================================
# Create Flask App
# ==========================================================

app = Flask(__name__)

# ==========================================================
# Load Best Model
# ==========================================================

print("=" * 60)
print("Loading Best Model...")
print("=" * 60)

model = joblib.load(
    "models/best_xgboost.pkl"
)

print("Model Loaded Successfully")

# ==========================================================
# Load Scaler
# ==========================================================

scaler = joblib.load(
    "models/scaler.pkl"
)

# ==========================================================
# Load Label Encoders
# ==========================================================

store_encoder = joblib.load(
    "models/Store_encoder.pkl"
)

product_encoder = joblib.load(
    "models/Product_encoder.pkl"
)

promotion_encoder = joblib.load(
    "models/Promotion_encoder.pkl"
)

holiday_encoder = joblib.load(
    "models/Holiday_Name_encoder.pkl"
)

day_encoder = joblib.load(
    "models/Day_Of_Week_encoder.pkl"
)

month_encoder = joblib.load(
    "models/Month_Name_encoder.pkl"
)

festival_encoder = joblib.load(
    "models/Festival_Name_encoder.pkl"
)

isfestival_encoder = joblib.load(
    "models/Is_Festival_encoder.pkl"
)

rain_encoder = joblib.load(
    "models/Rain_Category_encoder.pkl"
)

temperature_encoder = joblib.load(
    "models/Temperature_Category_encoder.pkl"
)

# ==========================================================
# Home Page
# ==========================================================

@app.route("/")
def home():

    return render_template(

        "index.html",

        stores=store_encoder.classes_,

        products=product_encoder.classes_,

        promotions=promotion_encoder.classes_,

        holidays=holiday_encoder.classes_,

        weekdays=day_encoder.classes_,

        months=month_encoder.classes_,

        festivals=festival_encoder.classes_,

        isfestivals=isfestival_encoder.classes_,

        rain_categories=rain_encoder.classes_,

        temperature_categories=temperature_encoder.classes_

    )
# ==========================================================
# Prediction Route
# ==========================================================

@app.route("/predict", methods=["POST"])
def predict():

    # ======================================================
    # Read Input From Form
    # ======================================================

    store = request.form["Store"]

    product = request.form["Product"]

    units_sold = int(request.form["Units Sold"])

    price = float(request.form["Price"])

    discount = float(request.form["Discount"])

    promotion = request.form["Promotion"]

    stock = int(request.form["Stock"])

    inventory = int(request.form["Inventory"])

    temperature = float(request.form["Temperature"])

    rainfall = float(request.form["Rainfall"])

    holiday_name = request.form["Holiday_Name"]

    is_holiday = int(request.form["Is_Holiday"])

    day_of_week = request.form["Day_Of_Week"]

    month_name = request.form["Month_Name"]

    month = int(request.form["Month"])

    quarter = int(request.form["Quarter"])

    year = int(request.form["Year"])

    weekend = int(request.form["Weekend"])

    search_interest = float(request.form["Search_Interest"])

    is_festival = request.form["Is_Festival"]

    festival_name = request.form["Festival_Name"]

    day = int(request.form["Day"])

    week = int(request.form["Week"])

    dayofyear = int(request.form["DayOfYear"])

    is_month_start = int(request.form["IsMonthStart"])

    is_month_end = int(request.form["IsMonthEnd"])

    # ======================================================
    # Feature Engineering
    # ======================================================

    final_price = price * (1 - discount)

    inventory_ratio = stock / (inventory + 1)

    sales_lag_1 = units_sold

    sales_lag_7 = units_sold

    sales_lag_30 = units_sold

    rolling_mean_7 = units_sold

    rolling_mean_30 = units_sold

    # ======================================================
    # Rain Category
    # ======================================================

    if rainfall == 0:

        rain_category = "No Rain"

    elif rainfall < 20:

        rain_category = "Light Rain"

    elif rainfall < 50:

        rain_category = "Moderate Rain"

    else:

        rain_category = "Heavy Rain"

    # ======================================================
    # Temperature Category
    # ======================================================

    if temperature < 20:

        temperature_category = "Cold"

    elif temperature < 30:

        temperature_category = "Normal"

    else:

        temperature_category = "Hot"

    # ======================================================
    # Label Encoding
    # ======================================================

    store = store_encoder.transform([store])[0]

    product = product_encoder.transform([product])[0]

    promotion = promotion_encoder.transform([promotion])[0]

    holiday_name = holiday_encoder.transform([holiday_name])[0]

    day_of_week = day_encoder.transform([day_of_week])[0]

    month_name = month_encoder.transform([month_name])[0]

    is_festival = isfestival_encoder.transform([is_festival])[0]

    festival_name = festival_encoder.transform([festival_name])[0]

    rain_category = rain_encoder.transform([rain_category])[0]

    temperature_category = temperature_encoder.transform(
        [temperature_category]
    )[0]
        # ======================================================
    # Create DataFrame
    # ======================================================

    input_data = pd.DataFrame([{

        "Store": store,

        "Product": product,

        "Units Sold": units_sold,

        "Price": price,

        "Discount": discount,

        "Promotion": promotion,

        "Stock": stock,

        "Inventory": inventory,

        "Temperature": temperature,

        "Rainfall": rainfall,

        "Holiday_Name": holiday_name,

        "Is_Holiday": is_holiday,

        "Day_Of_Week": day_of_week,

        "Month": month,

        "Month_Name": month_name,

        "Quarter": quarter,

        "Year": year,

        "Weekend": weekend,

        "Search_Interest": search_interest,

        "Is_Festival": is_festival,

        "Festival_Name": festival_name,

        "Day": day,

        "Week": week,

        "DayOfYear": dayofyear,

        "IsMonthStart": is_month_start,

        "IsMonthEnd": is_month_end,

        "Final_Price": final_price,

        "Inventory_Ratio": inventory_ratio,

        "Sales_Lag_1": sales_lag_1,

        "Sales_Lag_7": sales_lag_7,

        "Sales_Lag_30": sales_lag_30,

        "Rolling_Mean_7": rolling_mean_7,

        "Rolling_Mean_30": rolling_mean_30,

        "Rain_Category": rain_category,

        "Temperature_Category": temperature_category

    }])

    # ======================================================
    # Prediction
    # ======================================================

    prediction = model.predict(input_data)

    predicted_sales = round(float(prediction[0]), 2)

    # ======================================================
    # Return Result
    # ======================================================

    return render_template(

        "index.html",

        prediction_text=f"Predicted Sales : ₹ {predicted_sales}"

    )


# ==========================================================
# Run Flask Application
# ==========================================================

if __name__ == "__main__":

    app.run(

        debug=True

    )