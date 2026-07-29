import pandas as pd
import numpy as np

import pandas as pd
import numpy as np
import random

# -----------------------------
# Configuration
# -----------------------------
np.random.seed(42)
random.seed(42)

# Date Range
dates = pd.date_range(start="2024-01-01", end="2026-06-30", freq="D")

# Stores
stores = [
    "Store A",
    "Store B",
    "Store C",
    "Store D",
    "Store E"
]

# Products with price ranges
products = {
    "Laptop": (700, 1200),
    "Mobile": (300, 900),
    "Headphones": (40, 150),
    "Keyboard": (20, 80),
    "Monitor": (150, 400),
    "Mouse": (15, 50),
    "Printer": (120, 350),
    "Tablet": (250, 700)
}

# Initial Inventory
inventory = {
    (store, product): random.randint(200, 500)
    for store in stores
    for product in products
}

records = []

# -----------------------------
# Generate Data
# -----------------------------
for date in dates:

    for store in stores:

        for product, price_range in products.items():

            # Current Inventory
            stock = inventory[(store, product)]

            # Promotion Probability
            promotion = np.random.choice(
                ["Yes", "No"],
                p=[0.20, 0.80]
            )

            # Discount
            if promotion == "Yes":
                discount = round(np.random.uniform(0.05, 0.30), 2)
            else:
                discount = 0

            # Base Demand
            demand = np.random.randint(5, 25)

            # Weekend effect
            if date.weekday() >= 5:
                demand += np.random.randint(3, 10)

            # Promotion effect
            if promotion == "Yes":
                demand += np.random.randint(5, 20)

            # Can't sell more than stock
            units_sold = min(stock, demand)

            # Random price within range
            price = round(np.random.uniform(*price_range), 2)

            # Sales Amount
            sales = round(units_sold * price * (1 - discount), 2)

            # Update Inventory
            inventory[(store, product)] -= units_sold

            # Replenishment if inventory low
            if inventory[(store, product)] < 50:
                inventory[(store, product)] += random.randint(200, 400)

            remaining_inventory = inventory[(store, product)]

            records.append([
                date.strftime("%Y-%m-%d"),
                store,
                product,
                units_sold,
                price,
                discount,
                promotion,
                stock,
                remaining_inventory,
                sales
            ])

# -----------------------------
# Create DataFrame
# -----------------------------
df = pd.DataFrame(records, columns=[
    "Date",
    "Store",
    "Product",
    "Units Sold",
    "Price",
    "Discount",
    "Promotion",
    "Stock",
    "Inventory",
    "Sales"
])

# -----------------------------
# Save to CSV
# -----------------------------
df.to_csv("data/raw/synthetic_sales_data.csv", index=False)

print(df.head())
print("\nRows Generated:", len(df))



