import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# CANTEEN SALES ANALYTICS
# ==========================================

# Load dataset
df = pd.read_csv("Balaji Fast Food Sales.csv")

print("=" * 60)
print("CANTEEN SALES ANALYTICS")
print("=" * 60)

# ==========================================
# 1. DATA CLEANING
# ==========================================

# Convert date column
df["date"] = pd.to_datetime(
    df["date"],
    format="mixed",
    dayfirst=True,
    errors="coerce"
)

# Fill missing transaction types
df["transaction_type"] = df["transaction_type"].fillna("Unknown")

# Remove duplicates
df = df.drop_duplicates()

print("\nData cleaning completed successfully!")

# ==========================================
# 2. BASIC SALES INFORMATION
# ==========================================

total_orders = df["order_id"].nunique()
total_quantity = df["quantity"].sum()
total_revenue = df["transaction_amount"].sum()
average_order_value = df["transaction_amount"].mean()

print("\n" + "=" * 60)
print("BASIC SALES INFORMATION")
print("=" * 60)

print("Total Orders:", total_orders)
print("Total Items Sold:", total_quantity)
print("Total Revenue: ₹", total_revenue)
print("Average Transaction Amount: ₹", round(average_order_value, 2))

# ==========================================
# 3. TOP-SELLING FOOD ITEMS
# ==========================================

item_sales = df.groupby("item_name")["quantity"].sum().sort_values(
    ascending=False
)

print("\n" + "=" * 60)
print("TOP-SELLING FOOD ITEMS")
print("=" * 60)

print(item_sales)

# Best-selling item
best_item = item_sales.idxmax()
best_item_quantity = item_sales.max()

print("\nBest-Selling Item:", best_item)
print("Quantity Sold:", best_item_quantity)

# ==========================================
# 4. REVENUE BY FOOD ITEM
# ==========================================

item_revenue = df.groupby("item_name")["transaction_amount"].sum().sort_values(
    ascending=False
)

print("\n" + "=" * 60)
print("REVENUE BY FOOD ITEM")
print("=" * 60)

print(item_revenue)

# ==========================================
# 5. SALES BY TIME OF DAY
# ==========================================

time_sales = df.groupby("time_of_sale")["transaction_amount"].sum().sort_values(
    ascending=False
)

print("\n" + "=" * 60)
print("SALES BY TIME OF DAY")
print("=" * 60)

print(time_sales)

best_time = time_sales.idxmax()

print("\nHighest Revenue Time:", best_time)

# ==========================================
# 6. QUANTITY SOLD BY TIME OF DAY
# ==========================================

time_quantity = df.groupby("time_of_sale")["quantity"].sum()

print("\n" + "=" * 60)
print("QUANTITY SOLD BY TIME OF DAY")
print("=" * 60)

print(time_quantity)

# ==========================================
# 7. TRANSACTION TYPE ANALYSIS
# ==========================================

transaction_sales = df.groupby("transaction_type")[
    "transaction_amount"
].sum().sort_values(ascending=False)

print("\n" + "=" * 60)
print("SALES BY TRANSACTION TYPE")
print("=" * 60)

print(transaction_sales)

# ==========================================
# 8. ITEM TYPE ANALYSIS
# ==========================================

item_type_sales = df.groupby("item_type")["transaction_amount"].sum().sort_values(
    ascending=False
)

print("\n" + "=" * 60)
print("SALES BY ITEM TYPE")
print("=" * 60)

print(item_type_sales)

# ==========================================
# 9. DAILY SALES
# ==========================================

daily_sales = df.groupby("date")["transaction_amount"].sum()

print("\n" + "=" * 60)
print("DAILY SALES")
print("=" * 60)

print(daily_sales.head(10))

# ==========================================
# 10. VISUALIZATION 1
# TOP FOOD ITEMS
# ==========================================

plt.figure(figsize=(10, 6))

item_sales.plot(kind="bar")

plt.title("Quantity Sold by Food Item")
plt.xlabel("Food Item")
plt.ylabel("Quantity Sold")
plt.xticks(rotation=45)
plt.tight_layout()

plt.show()

# ==========================================
# 11. VISUALIZATION 2
# REVENUE BY FOOD ITEM
# ==========================================

plt.figure(figsize=(10, 6))

item_revenue.plot(kind="bar")

plt.title("Revenue by Food Item")
plt.xlabel("Food Item")
plt.ylabel("Revenue (₹)")
plt.xticks(rotation=45)
plt.tight_layout()

plt.show()

# ==========================================
# 12. VISUALIZATION 3
# SALES BY TIME OF DAY
# ==========================================

plt.figure(figsize=(8, 5))

time_sales.plot(kind="bar")

plt.title("Sales by Time of Day")
plt.xlabel("Time of Sale")
plt.ylabel("Revenue (₹)")
plt.xticks(rotation=0)
plt.tight_layout()

plt.show()

# ==========================================
# 13. VISUALIZATION 4
# TRANSACTION TYPE
# ==========================================

plt.figure(figsize=(8, 5))

transaction_sales.plot(kind="bar")

plt.title("Revenue by Transaction Type")
plt.xlabel("Transaction Type")
plt.ylabel("Revenue (₹)")
plt.xticks(rotation=0)
plt.tight_layout()

plt.show()

# ==========================================
# 14. VISUALIZATION 5
# ITEM TYPE
# ==========================================

plt.figure(figsize=(8, 5))

item_type_sales.plot(kind="bar")

plt.title("Revenue by Item Type")
plt.xlabel("Item Type")
plt.ylabel("Revenue (₹)")
plt.xticks(rotation=0)
plt.tight_layout()

plt.show()

# ==========================================
# PROJECT COMPLETED
# ==========================================

print("\n" + "=" * 60)
print("SALES ANALYTICS COMPLETED SUCCESSFULLY!")
print("=" * 60)