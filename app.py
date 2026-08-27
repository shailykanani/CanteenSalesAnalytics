import numpy as np
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from demand_prediction import predict_demand


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Canteen Sales Analytics",
    page_icon="🍔",
    layout="wide"
)


# ============================================================
# LOAD DATASET
# ============================================================

@st.cache_data
def load_data():

    df = pd.read_csv(
        "Balaji Fast Food Sales.csv"
    )

    df.columns = df.columns.str.strip()

    # Convert date column
    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    return df


# Load dataset
df = load_data()


# ============================================================
# TITLE
# ============================================================

st.title(
    "🍔 Canteen Sales Analytics & Food Demand Prediction"
)

st.write(
    "Analyze canteen sales data and predict food demand "
    "using Machine Learning."
)


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

st.sidebar.title("📊 Navigation")

page = st.sidebar.radio(
    "Select Section",
    [
        "Dashboard",
        "Sales Analysis",
        "Food Analysis",
        "Demand Prediction"
    ]
)


# ============================================================
# DASHBOARD
# ============================================================

if page == "Dashboard":

    st.header("📊 Canteen Sales Dashboard")

    st.write(
        "Overview of the canteen's sales performance."
    )

    # --------------------------------------------------------
    # KEY METRICS
    # --------------------------------------------------------

    total_orders = df["order_id"].nunique()

    total_quantity = df["quantity"].sum()

    total_revenue = df[
        "transaction_amount"
    ].sum()

    average_transaction = df[
        "transaction_amount"
    ].mean()

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.metric(
            "🧾 Total Orders",
            total_orders
        )

    with col2:

        st.metric(
            "🍔 Items Sold",
            int(total_quantity)
        )

    with col3:

        st.metric(
            "💰 Total Revenue",
            f"₹{total_revenue:,.2f}"
        )

    with col4:

        st.metric(
            "📈 Avg. Transaction",
            f"₹{average_transaction:,.2f}"
        )

    st.divider()

    # --------------------------------------------------------
    # MOST POPULAR FOOD ITEMS
    # --------------------------------------------------------

    st.subheader(
        "🍴 Most Popular Food Items"
    )

    item_sales = (
        df.groupby("item_name")["quantity"]
        .sum()
        .sort_values(
            ascending=False
        )
    )

    fig, ax = plt.subplots()

    item_sales.plot(
        kind="bar",
        ax=ax
    )

    ax.set_xlabel(
        "Food Item"
    )

    ax.set_ylabel(
        "Quantity Sold"
    )

    ax.set_title(
        "Food Items by Quantity Sold"
    )

    plt.xticks(
        rotation=45,
        ha="right"
    )

    plt.tight_layout()

    st.pyplot(fig)

    plt.close(fig)


# ============================================================
# SALES ANALYSIS
# ============================================================

elif page == "Sales Analysis":

    st.header("📈 Sales Analysis")

    # --------------------------------------------------------
    # DAILY REVENUE
    # --------------------------------------------------------

    st.subheader(
        "💰 Daily Revenue"
    )

    daily_sales = (
        df.groupby("date")[
            "transaction_amount"
        ]
        .sum()
        .reset_index()
    )

    fig, ax = plt.subplots()

    ax.plot(
        daily_sales["date"],
        daily_sales["transaction_amount"]
    )

    ax.set_xlabel(
        "Date"
    )

    ax.set_ylabel(
        "Revenue (₹)"
    )

    ax.set_title(
        "Daily Revenue Trend"
    )

    plt.xticks(
        rotation=45
    )

    plt.tight_layout()

    st.pyplot(fig)

    plt.close(fig)

    st.divider()

    # --------------------------------------------------------
    # TRANSACTION TYPE
    # --------------------------------------------------------

    st.subheader(
        "💳 Transaction Type"
    )

    transaction_data = (
        df["transaction_type"]
        .fillna("Unknown")
        .value_counts()
    )

    fig, ax = plt.subplots()

    transaction_data.plot(
        kind="pie",
        autopct="%1.1f%%",
        ax=ax
    )

    ax.set_ylabel("")

    ax.set_title(
        "Transactions by Payment Type"
    )

    st.pyplot(fig)

    plt.close(fig)

    st.divider()

    # --------------------------------------------------------
    # SALES BY ITEM TYPE
    # --------------------------------------------------------

    st.subheader(
        "🍴 Sales by Food Type"
    )

    type_sales = (
        df.groupby("item_type")[
            "quantity"
        ]
        .sum()
        .sort_values(
            ascending=False
        )
    )

    fig, ax = plt.subplots()

    type_sales.plot(
        kind="bar",
        ax=ax
    )

    ax.set_xlabel(
        "Food Type"
    )

    ax.set_ylabel(
        "Quantity Sold"
    )

    ax.set_title(
        "Quantity Sold by Food Type"
    )

    plt.xticks(
        rotation=45,
        ha="right"
    )

    plt.tight_layout()

    st.pyplot(fig)

    plt.close(fig)


# ============================================================
# FOOD ANALYSIS
# ============================================================

elif page == "Food Analysis":

    st.header("🍔 Food Item Analysis")

    st.write(
        "Select a food item to view its sales performance."
    )

    # --------------------------------------------------------
    # FOOD ITEM SELECTION
    # --------------------------------------------------------

    food_items = sorted(
        df["item_name"]
        .dropna()
        .unique()
    )

    selected_item = st.selectbox(
        "🍴 Select Food Item",
        food_items
    )

    # Filter selected food
    item_df = df[
        df["item_name"]
        == selected_item
    ]

    # --------------------------------------------------------
    # ITEM METRICS
    # --------------------------------------------------------

    total_item_quantity = item_df[
        "quantity"
    ].sum()

    total_item_revenue = item_df[
        "transaction_amount"
    ].sum()

    average_item_price = item_df[
        "item_price"
    ].mean()

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "📦 Total Quantity Sold",
            int(total_item_quantity)
        )

    with col2:

        st.metric(
            "💰 Total Revenue",
            f"₹{total_item_revenue:,.2f}"
        )

    with col3:

        st.metric(
            "🏷️ Average Price",
            f"₹{average_item_price:,.2f}"
        )

    st.divider()

    # --------------------------------------------------------
    # FOOD ITEM SALES TREND
    # --------------------------------------------------------

    st.subheader(
        f"📊 Sales Trend — {selected_item}"
    )

    item_trend = (
        item_df.groupby("date")[
            "quantity"
        ]
        .sum()
        .reset_index()
    )

    fig, ax = plt.subplots()

    ax.plot(
        item_trend["date"],
        item_trend["quantity"]
    )

    ax.set_xlabel(
        "Date"
    )

    ax.set_ylabel(
        "Quantity Sold"
    )

    ax.set_title(
        f"Sales Trend for {selected_item}"
    )

    plt.xticks(
        rotation=45
    )

    plt.tight_layout()

    st.pyplot(fig)

    plt.close(fig)

    st.divider()

    # --------------------------------------------------------
    # ITEM INFORMATION
    # --------------------------------------------------------

    st.subheader(
        "ℹ️ Food Item Information"
    )

    item_type = item_df[
        "item_type"
    ].mode()

    if len(item_type) > 0:
        item_category = item_type.iloc[0]
    else:
        item_category = "Unknown"

    st.write(
        f"**Food Item:** {selected_item}"
    )

    st.write(
        f"**Food Type:** {item_category}"
    )

    st.write(
        f"**Number of Transactions:** "
        f"{len(item_df)}"
    )


# ============================================================
# DEMAND PREDICTION
# ============================================================

elif page == "Demand Prediction":

    st.header(
        "🔮 Food Demand Prediction"
    )

    st.write(
        "Select the food item, time period, and transaction "
        "type to predict the expected food demand."
    )

    st.divider()

    # --------------------------------------------------------
    # FOOD ITEM
    # --------------------------------------------------------

    food_items = sorted(
        df["item_name"]
        .dropna()
        .unique()
    )

    selected_food = st.selectbox(
        "🍔 Select Food Item",
        food_items
    )

    # --------------------------------------------------------
    # TIME PERIOD
    # --------------------------------------------------------

    selected_time = st.selectbox(
        "🕐 Select Time Period",
        [
            "Morning",
            "Afternoon",
            "Evening",
            "Night"
        ]
    )

    # --------------------------------------------------------
    # TRANSACTION TYPE
    # --------------------------------------------------------

    transaction_types = sorted(
        df["transaction_type"]
        .dropna()
        .astype(str)
        .unique()
    )

    # Add Unknown for missing transaction values
    if "Unknown" not in transaction_types:

        transaction_types.append(
            "Unknown"
        )

    selected_transaction = st.selectbox(
        "💳 Select Transaction Type",
        transaction_types
    )

    st.write("")

    # --------------------------------------------------------
    # PREDICTION BUTTON
    # --------------------------------------------------------

    predict_button = st.button(
        "🔮 Predict Demand",
        use_container_width=True
    )

    if predict_button:

        try:

            # Call ML model
            prediction = predict_demand(
                df,
                selected_food,
                selected_time,
                selected_transaction
            )

            st.divider()

            # ------------------------------------------------
            # PREDICTION RESULT
            # ------------------------------------------------

            st.subheader(
                "📊 Prediction Result"
            )

            col1, col2 = st.columns(2)

            with col1:

                st.metric(
                    "Predicted Demand",
                    f"{prediction} units"
                )

            with col2:

                if prediction >= 15:

                    demand_level = "🔥 High Demand"

                elif prediction >= 8:

                    demand_level = "📈 Medium Demand"

                else:

                    demand_level = "📉 Low Demand"

                st.metric(
                    "Demand Level",
                    demand_level
                )

            st.success(
                f"Expected demand for **{selected_food}** "
                f"during **{selected_time}** is approximately "
                f"**{prediction} units**."
            )

            # ------------------------------------------------
            # INPUT SUMMARY
            # ------------------------------------------------

            st.subheader(
                "📋 Prediction Details"
            )

            detail_col1, detail_col2, detail_col3 = (
                st.columns(3)
            )

            with detail_col1:

                st.write(
                    f"🍔 **Food:** {selected_food}"
                )

            with detail_col2:

                st.write(
                    f"🕐 **Time:** {selected_time}"
                )

            with detail_col3:

                st.write(
                    f"💳 **Transaction:** "
                    f"{selected_transaction}"
                )

            st.divider()

            # ------------------------------------------------
            # STOCK RECOMMENDATION
            # ------------------------------------------------

            st.subheader(
                "💡 Stock Recommendation"
            )

            recommended_stock = int(
                np.ceil(prediction * 1.10)
            ) if prediction > 0 else 0

            if prediction >= 15:

                st.write(
                    f"🔥 **High demand expected.** "
                    f"Prepare approximately **{recommended_stock} "
                    f"units** to maintain sufficient stock."
                )

            elif prediction >= 8:

                st.write(
                    f"📈 **Moderate demand expected.** "
                    f"Maintain approximately **{recommended_stock} "
                    f"units** in stock."
                )

            else:

                st.write(
                    f"📉 **Low demand expected.** "
                    f"Prepare around **{recommended_stock} "
                    f"units** and avoid overstocking."
                )

        except Exception as e:

            st.error(
                f"Unable to predict demand: {e}"
            )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Canteen Sales Analytics & Food Demand Prediction System | "
    "Python for Data Science Mini Project | "
    "Author: Shaily Kanani"
)