import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Canteen Sales Analytics",
    page_icon="🍔",
    layout="wide"
)


# ==========================================
# TITLE
# ==========================================

st.title("🍔 Canteen Sales Analytics & Food Demand Prediction")
st.write(
    "Analyze canteen sales data and predict food demand using Machine Learning."
)


# ==========================================
# LOAD DATA
# ==========================================

df = pd.read_csv("Balaji Fast Food Sales.csv")


# ==========================================
# DATA CLEANING
# ==========================================

df["date"] = pd.to_datetime(
    df["date"],
    format="mixed",
    dayfirst=True,
    errors="coerce"
)

df["transaction_type"] = df["transaction_type"].fillna("Unknown")

df = df.drop_duplicates()

df = df.dropna(subset=["date"])


# ==========================================
# CREATE DATE FEATURES
# ==========================================

df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month
df["day_of_week"] = df["date"].dt.dayofweek


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("📌 Navigation")

page = st.sidebar.radio(
    "Select Section",
    [
        "Dashboard",
        "Sales Analytics",
        "Demand Prediction"
    ]
)


# ==========================================
# DASHBOARD
# ==========================================

if page == "Dashboard":

    st.header("📊 Canteen Sales Dashboard")

    total_orders = df["order_id"].nunique()
    total_revenue = df["transaction_amount"].sum()
    total_items = df["quantity"].sum()
    average_order = df["transaction_amount"].mean()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "🧾 Total Orders",
        total_orders
    )

    col2.metric(
        "💰 Total Revenue",
        f"₹{total_revenue:,.0f}"
    )

    col3.metric(
        "🍔 Items Sold",
        total_items
    )

    col4.metric(
        "💵 Avg. Order Value",
        f"₹{average_order:,.2f}"
    )

    st.divider()

    st.subheader("🏆 Top Selling Food Items")

    item_sales = (
        df.groupby("item_name")["quantity"]
        .sum()
        .sort_values(ascending=False)
    )

    st.bar_chart(item_sales)

    st.subheader("⏰ Sales by Time of Day")

    time_sales = (
        df.groupby("time_of_sale")["transaction_amount"]
        .sum()
    )

    st.bar_chart(time_sales)


# ==========================================
# SALES ANALYTICS
# ==========================================

elif page == "Sales Analytics":

    st.header("📈 Sales Analytics")

    # --------------------------------------
    # Revenue by Food Item
    # --------------------------------------

    st.subheader("💰 Revenue by Food Item")

    item_revenue = (
        df.groupby("item_name")["transaction_amount"]
        .sum()
        .sort_values(ascending=False)
    )

    st.bar_chart(item_revenue)

    # --------------------------------------
    # Transaction Type
    # --------------------------------------

    st.subheader("💳 Revenue by Transaction Type")

    transaction_sales = (
        df.groupby("transaction_type")["transaction_amount"]
        .sum()
    )

    st.bar_chart(transaction_sales)

    # --------------------------------------
    # Item Type
    # --------------------------------------

    st.subheader("🍽️ Revenue by Item Type")

    item_type_sales = (
        df.groupby("item_type")["transaction_amount"]
        .sum()
    )

    st.bar_chart(item_type_sales)

    # --------------------------------------
    # Time of Sale
    # --------------------------------------

    st.subheader("⏰ Sales by Time of Day")

    time_sales = (
        df.groupby("time_of_sale")["transaction_amount"]
        .sum()
    )

    st.bar_chart(time_sales)

    # --------------------------------------
    # Daily Sales
    # --------------------------------------

    st.subheader("📅 Daily Sales Trend")

    daily_sales = (
        df.groupby("date")["transaction_amount"]
        .sum()
        .sort_index()
    )

    st.line_chart(daily_sales)


# ==========================================
# DEMAND PREDICTION
# ==========================================

elif page == "Demand Prediction":

    st.header("🤖 Food Demand Prediction")

    st.write(
        "Select the food item and other conditions to predict expected demand."
    )

    # --------------------------------------
    # Prepare ML Data
    # --------------------------------------

    X = df[
        [
            "item_name",
            "item_type",
            "item_price",
            "transaction_type",
            "time_of_sale",
            "year",
            "month",
            "day_of_week"
        ]
    ]

    y = df["quantity"]

    categorical_features = [
        "item_name",
        "item_type",
        "transaction_type",
        "time_of_sale"
    ]

    numerical_features = [
        "item_price",
        "year",
        "month",
        "day_of_week"
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features
            )
        ],
        remainder="passthrough"
    )

    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model)
        ]
    )

    # --------------------------------------
    # Train Model
    # --------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    pipeline.fit(X_train, y_train)

    # --------------------------------------
    # Model Performance
    # --------------------------------------

    predictions = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    col1, col2 = st.columns(2)

    col1.metric(
        "MAE",
        round(mae, 2)
    )

    col2.metric(
        "R² Score",
        round(r2, 2)
    )

    st.divider()

    # --------------------------------------
    # User Inputs
    # --------------------------------------

    st.subheader("🔮 Predict Food Demand")

    col1, col2 = st.columns(2)

    with col1:

        selected_item = st.selectbox(
            "Select Food Item",
            sorted(df["item_name"].unique())
        )

        selected_time = st.selectbox(
            "Time of Sale",
            sorted(df["time_of_sale"].unique())
        )

    with col2:

        selected_transaction = st.selectbox(
            "Transaction Type",
            sorted(df["transaction_type"].unique())
        )

        selected_price = st.number_input(
            "Food Price",
            min_value=1,
            value=int(
                df[
                    df["item_name"] == selected_item
                ]["item_price"].mean()
            )
        )

    # --------------------------------------
    # Item Type
    # --------------------------------------

    selected_item_type = df[
        df["item_name"] == selected_item
    ]["item_type"].mode()[0]

    # --------------------------------------
    # Current Date Features
    # --------------------------------------

    selected_year = int(df["year"].max())
    selected_month = int(df["month"].max())

    selected_day_of_week = 0

    # --------------------------------------
    # Prediction Data
    # --------------------------------------

    new_data = pd.DataFrame(
        {
            "item_name": [selected_item],
            "item_type": [selected_item_type],
            "item_price": [selected_price],
            "transaction_type": [selected_transaction],
            "time_of_sale": [selected_time],
            "year": [selected_year],
            "month": [selected_month],
            "day_of_week": [selected_day_of_week]
        }
    )

    # --------------------------------------
    # Predict
    # --------------------------------------

    if st.button("🔮 Predict Demand"):

        predicted_quantity = pipeline.predict(
            new_data
        )[0]

        st.success(
            f"Predicted Demand for {selected_item}: "
            f"{predicted_quantity:.2f} units"
        )

        st.info(
            "This prediction is generated using the "
            "Random Forest Machine Learning model."
        )


# ==========================================
# FOOTER
# ==========================================

st.sidebar.divider()

st.sidebar.write(
    "Canteen Sales Analytics & Food Demand Prediction"
)

st.sidebar.write(
    "Python | Pandas | Scikit-learn | Streamlit"
)