import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder


def prepare_data(df):

    data = df.copy()

    data.columns = data.columns.str.strip()

    # Date
    data["date"] = pd.to_datetime(
        data["date"],
        errors="coerce"
    )

    data["day"] = data["date"].dt.day
    data["month"] = data["date"].dt.month
    data["day_of_week"] = data["date"].dt.dayofweek

    # Time
    time_values = pd.to_datetime(
        data["time_of_sale"],
        format="%H:%M:%S",
        errors="coerce"
    )

    data["hour"] = time_values.dt.hour

    data["hour"] = data["hour"].fillna(
        data["hour"].median()
    )

    # Transaction type
    data["transaction_type"] = data[
        "transaction_type"
    ].fillna("Unknown")

    # Remove missing values
    data = data.dropna(
        subset=[
            "item_name",
            "item_type",
            "item_price",
            "quantity"
        ]
    )

    return data


def get_time_period(hour):

    if 5 <= hour < 12:
        return "Morning"

    elif 12 <= hour < 17:
        return "Afternoon"

    elif 17 <= hour < 21:
        return "Evening"

    else:
        return "Night"


def predict_demand(
    df,
    food_item,
    time_period,
    transaction_type
):

    data = prepare_data(df)

    # -----------------------------------------
    # Convert time into period
    # -----------------------------------------

    data["time_period"] = data["hour"].apply(
        get_time_period
    )

    # -----------------------------------------
    # Encode transaction type
    # -----------------------------------------

    transaction_encoder = LabelEncoder()

    data["transaction_encoded"] = (
        transaction_encoder.fit_transform(
            data["transaction_type"].astype(str)
        )
    )

    # -----------------------------------------
    # Encode time period
    # -----------------------------------------

    time_encoder = LabelEncoder()

    data["time_encoded"] = (
        time_encoder.fit_transform(
            data["time_period"]
        )
    )

    # -----------------------------------------
    # Filter food item
    # -----------------------------------------

    item_data = data[
        data["item_name"].astype(str).str.lower().str.strip()
        == str(food_item).lower().strip()
    ].copy()

    if item_data.empty:

        raise ValueError(
            f"No sales data found for {food_item}"
        )

    # -----------------------------------------
    # Historical demand
    # -----------------------------------------

    item_data = item_data.sort_values("date")

    item_data["previous_quantity"] = (
        item_data["quantity"]
        .shift(1)
        .fillna(
            item_data["quantity"].mean()
        )
    )

    item_data["rolling_demand"] = (
        item_data["quantity"]
        .rolling(
            window=5,
            min_periods=1
        )
        .mean()
    )

    # -----------------------------------------
    # Features
    # -----------------------------------------

    features = [
        "item_price",
        "day",
        "month",
        "day_of_week",
        "hour",
        "transaction_encoded",
        "time_encoded",
        "previous_quantity",
        "rolling_demand"
    ]

    X = item_data[features]

    y = item_data["quantity"]

    # -----------------------------------------
    # Train model
    # -----------------------------------------

    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        random_state=42
    )

    model.fit(X, y)

    # -----------------------------------------
    # Select transaction encoding
    # -----------------------------------------

    if transaction_type in transaction_encoder.classes_:

        transaction_value = (
            transaction_encoder.transform(
                [transaction_type]
            )[0]
        )

    else:

        transaction_value = 0

    # -----------------------------------------
    # Select time encoding
    # -----------------------------------------

    if time_period in time_encoder.classes_:

        time_value = (
            time_encoder.transform(
                [time_period]
            )[0]
        )

    else:

        time_value = 0

    # -----------------------------------------
    # Use average/latest values
    # -----------------------------------------

    latest = item_data.iloc[-1]

    prediction_input = pd.DataFrame({

        "item_price": [
            item_data["item_price"].mean()
        ],

        "day": [
            latest["day"]
        ],

        "month": [
            latest["month"]
        ],

        "day_of_week": [
            latest["day_of_week"]
        ],

        "hour": [
            latest["hour"]
        ],

        "transaction_encoded": [
            transaction_value
        ],

        "time_encoded": [
            time_value
        ],

        "previous_quantity": [
            latest["quantity"]
        ],

        "rolling_demand": [
            latest["rolling_demand"]
        ]

    })

    prediction = model.predict(
        prediction_input
    )[0]

    prediction = max(
        0,
        prediction
    )

    return round(
        float(prediction),
        2
    )