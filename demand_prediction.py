import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ==========================================
# FOOD DEMAND PREDICTION SYSTEM
# ==========================================

print("=" * 60)
print("FOOD DEMAND PREDICTION SYSTEM")
print("=" * 60)


# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv("Balaji Fast Food Sales.csv")

print("\nDataset loaded successfully!")
print("Total records:", len(df))


# ==========================================
# 2. DATA CLEANING
# ==========================================

# Convert date
df["date"] = pd.to_datetime(
    df["date"],
    format="mixed",
    dayfirst=True,
    errors="coerce"
)

# Fill missing transaction type
df["transaction_type"] = df["transaction_type"].fillna("Unknown")

# Remove duplicate records
df = df.drop_duplicates()

# Remove rows where date conversion failed
df = df.dropna(subset=["date"])


# ==========================================
# 3. CREATE DATE FEATURES
# ==========================================

df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month
df["day"] = df["date"].dt.day
df["day_of_week"] = df["date"].dt.dayofweek


# ==========================================
# 4. SELECT FEATURES AND TARGET
# ==========================================

# Features used to predict demand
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

# Target variable
y = df["quantity"]


# ==========================================
# 5. CATEGORICAL AND NUMERICAL FEATURES
# ==========================================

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


# ==========================================
# 6. ENCODE CATEGORICAL DATA
# ==========================================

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


# ==========================================
# 7. CREATE RANDOM FOREST MODEL
# ==========================================

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)


# ==========================================
# 8. CREATE ML PIPELINE
# ==========================================

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ]
)


# ==========================================
# 9. SPLIT DATA
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))


# ==========================================
# 10. TRAIN MODEL
# ==========================================

print("\nTraining Random Forest model...")

pipeline.fit(X_train, y_train)

print("Model trained successfully!")


# ==========================================
# 11. MAKE PREDICTIONS
# ==========================================

y_pred = pipeline.predict(X_test)


# ==========================================
# 12. MODEL EVALUATION
# ==========================================

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = mse ** 0.5

r2 = r2_score(y_test, y_pred)


print("\n" + "=" * 60)
print("MODEL EVALUATION")
print("=" * 60)

print("Mean Absolute Error (MAE):", round(mae, 2))
print("Root Mean Squared Error (RMSE):", round(rmse, 2))
print("R² Score:", round(r2, 2))


# ==========================================
# 13. SAMPLE PREDICTIONS
# ==========================================

results = X_test.copy()

results["Actual Quantity"] = y_test.values
results["Predicted Quantity"] = y_pred.round(2)

print("\n" + "=" * 60)
print("SAMPLE DEMAND PREDICTIONS")
print("=" * 60)

print(results.head(10))


# ==========================================
# 14. PREDICT DEMAND FOR A NEW ORDER
# ==========================================

new_data = pd.DataFrame(
    {
        "item_name": ["Vadapav"],
        "item_type": ["Fastfood"],
        "item_price": [20],
        "transaction_type": ["Cash"],
        "time_of_sale": ["Afternoon"],
        "year": [2023],
        "month": [3],
        "day_of_week": [2]
    }
)

predicted_quantity = pipeline.predict(new_data)[0]

print("\n" + "=" * 60)
print("NEW FOOD DEMAND PREDICTION")
print("=" * 60)

print("Food Item: Vadapav")
print("Predicted Demand:", round(predicted_quantity, 2), "units")


# ==========================================
# PROJECT COMPLETED
# ==========================================

print("\n" + "=" * 60)
print("FOOD DEMAND PREDICTION COMPLETED SUCCESSFULLY!")
print("=" * 60)