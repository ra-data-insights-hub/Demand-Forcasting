# ==========================================
# Import Required Libraries
# ==========================================

import pandas as pd
import holidays

# ==========================================
# Create India Holiday Calendar
# ==========================================

india_holidays = holidays.India(years=[2024, 2025, 2026])

# ==========================================
# Create Date Range
# ==========================================

dates = pd.date_range(
    start="2024-01-01",
    end="2026-06-30"
)

# ==========================================
# Empty List
# ==========================================

festival_data = []

# ==========================================
# Check Every Date
# ==========================================

for date in dates:

    # Convert Timestamp to Date
    current_date = date.date()

    # Holiday Check
    if current_date in india_holidays:

        festival_name = india_holidays[current_date]

        is_festival = "Yes"

    else:

        festival_name = "No Festival"

        is_festival = "No"

    # Store Record
    festival_data.append([
        current_date,
        is_festival,
        festival_name
    ])

# ==========================================
# Create DataFrame
# ==========================================

festival_df = pd.DataFrame(
    festival_data,
    columns=[
        "Date",
        "Is_Festival",
        "Festival_Name"
    ]
)

# ==========================================
# Save CSV
# ==========================================

festival_df.to_csv(
    "data/raw/festival_data.csv",
    index=False
)

# ==========================================
# Show Output
# ==========================================

print(festival_df.head(20))

print()

print("Total Rows :", len(festival_df))

print()

print("festival_data.csv created successfully.")