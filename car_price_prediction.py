# ============================================================
#   CAR PRICE PREDICTION
#   Model: Linear Regression
#   Dataset: Car Price Prediction (Kaggle)
# ============================================================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ── 1. LOAD DATASET ─────────────────────────────────────────
df = pd.read_csv("car data.csv")

print("Dataset shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())
print("\nColumn names:")
print(df.columns.tolist())

# ── 2. CLEANING ─────────────────────────────────────────────
df = df.dropna()
print(f"\nAfter dropping nulls: {df.shape}")

# ── 3. FEATURE ENGINEERING ──────────────────────────────────
# Year se Car_Age banao — model ke liye zyada useful hai
df["Car_Age"] = 2024 - df["Year"]
df = df.drop("Year", axis=1)

# ── 4. ENCODE CATEGORICAL COLUMNS ───────────────────────────
df = pd.get_dummies(df, drop_first=True)
print(f"\nAfter encoding categoricals: {df.shape}")

# ── 5. FEATURE SELECTION ────────────────────────────────────
print("\nCorrelation with Selling_Price:")
print(df.corr()["Selling_Price"].sort_values(ascending=False))

X = df[["Present_Price", "Car_Age", "Driven_kms"]]
y = df["Selling_Price"]

# ── 6. TRAIN-TEST SPLIT ──────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\nTraining samples : {len(X_train)}")
print(f"Testing  samples : {len(X_test)}")

# ── 7. FEATURE SCALING ──────────────────────────────────────
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# ── 8. TRAIN MODEL ──────────────────────────────────────────
model = LinearRegression()
model.fit(X_train_scaled, y_train)

print("\nModel training complete!")

# ── 9. EVALUATE ─────────────────────────────────────────────
y_pred = model.predict(X_test_scaled)

mae  = mean_absolute_error(y_test, y_pred)
mse  = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2   = r2_score(y_test, y_pred)

print(f"\nMAE  (Mean Absolute Error) : {mae:.2f}")
print(f"RMSE (Root Mean Sq Error)  : {rmse:.2f}")
print(f"R2 Score                   : {r2:.4f}")
print("\nR2 Score samajh:")
print("  1.0 = perfect prediction")
print("  0.7+ = good model")
print("  <0.5 = weak model")

# ── 10. FEATURE IMPORTANCE ──────────────────────────────────
print("\nFeature Weights:")
for name, coef in sorted(zip(X.columns, model.coef_), key=lambda x: abs(x[1]), reverse=True):
    print(f"  {name:20s} : {coef:.4f}")
    
