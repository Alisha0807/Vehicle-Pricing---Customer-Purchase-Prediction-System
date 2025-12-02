# train_models_buying.py
# Usage: python train_models_buying.py
# Requirements: pandas, numpy, scikit-learn, xgboost, joblib

import os
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    roc_auc_score
)

import xgboost as xgb

# -------------------------
# CONFIG / PATHS
# -------------------------
CSV_PATH = "data/vehicle_combined_synthetic.csv"
MODELS_DIR = "models"
METRICS_PATH = os.path.join(MODELS_DIR, "metrics_buying.json")

# -------------------------
# LOAD DATASET
# -------------------------
if not os.path.exists(CSV_PATH):
    raise SystemExit(f"Dataset not found: {CSV_PATH}. Place dataset there and re-run.")

df = pd.read_csv(CSV_PATH)
print("Loaded dataset:", df.shape)

# -------------------------
# CREATE BUYING PRICE TARGET (synthetic) if not present
# -------------------------
np.random.seed(42)
if "seller_urgency" not in df.columns:
    df["seller_urgency"] = np.random.choice([0, 1, 2], size=len(df), p=[0.6, 0.3, 0.1])

if "dealer_margin" not in df.columns:
    df["dealer_margin"] = np.random.uniform(0.08, 0.18, size=len(df))

# negotiation_level expected already; if not, generate neutral values
if "negotiation_level" not in df.columns:
    df["negotiation_level"] = np.random.randint(1, 6, size=len(df))

# Compute factors
neg_fac = 1 - (df["negotiation_level"] - 1) * 0.03
cond_fac = df["condition_score"] / 100.0
urgency_disc = np.where(df["seller_urgency"] == 2, 0.93, np.where(df["seller_urgency"] == 1, 0.97, 1.0))
accident_factor = np.where(df.get("accident_history", 0) == 1, 0.85, 1.0)
service_factor = np.where(df.get("service_history", 1) == 1, 1.02, 0.98)

sell = df["price"].values
buying_price = sell * (1 - df["dealer_margin"].values) * cond_fac * neg_fac * urgency_disc * accident_factor * service_factor
buying_price = (buying_price * (1 + np.random.normal(0, 0.03, size=len(buying_price)))).clip(10000)
df["buying_price"] = np.round(buying_price, -2).astype(float)

print("Created buying_price column. Sample:")
print(df[["price", "dealer_margin", "condition_score", "negotiation_level", "seller_urgency", "buying_price"]].head())

# -------------------------
# FEATURES DEFINITION (ensure no duplicates)
# -------------------------
price_features = [
    "brand", "model", "year", "age", "km_driven", "fuel", "transmission",
    "owners", "condition_score", "service_history", "accident_history",
    "listing_city", "owner_type"
]

# For buy-price features include extra numeric fields — avoid duplicates
buyprice_extra = ["dealer_margin", "negotiation_level", "seller_urgency"]
buyprice_features = price_features + buyprice_extra
# remove duplicates while preserving order
buyprice_features = list(dict.fromkeys(buyprice_features))

purchase_features = [
    "brand", "model", "age", "km_driven", "fuel", "transmission", "owners",
    "condition_score", "listing_city", "owner_type",
    "customer_budget", "customer_income", "test_drive", "followups",
    "negotiation_level", "customer_age"
]

# -------------------------
# PREPROCESSORS (numeric + categorical)
# -------------------------
# Price preprocessor
numeric_price = ["age", "km_driven", "owners", "condition_score"]
cat_price = ["brand", "model", "fuel", "transmission", "service_history", "accident_history", "listing_city", "owner_type"]

num_pipe = Pipeline([("scaler", StandardScaler())])
cat_pipe = Pipeline([("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])

pre_price = ColumnTransformer([
    ("num", num_pipe, numeric_price),
    ("cat", cat_pipe, cat_price)
], remainder="drop")

# Buy-price preprocessor (includes dealer_margin, negotiation_level, seller_urgency as numeric)
numeric_buyprice = ["age", "km_driven", "owners", "condition_score", "dealer_margin", "negotiation_level", "seller_urgency"]
cat_buyprice = ["brand", "model", "fuel", "transmission", "service_history", "accident_history", "listing_city", "owner_type"]

pre_buyprice = ColumnTransformer([
    ("num", Pipeline([("scaler", StandardScaler())]), numeric_buyprice),
    ("cat", Pipeline([("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_buyprice)
], remainder="drop")

# Purchase probability preprocessor
numeric_buy = ["age", "km_driven", "owners", "condition_score", "customer_budget", "customer_income", "followups", "negotiation_level", "customer_age"]
cat_buy = ["brand", "model", "fuel", "transmission", "listing_city", "owner_type", "test_drive"]

pre_buy = ColumnTransformer([
    ("num", Pipeline([("scaler", StandardScaler())]), numeric_buy),
    ("cat", Pipeline([("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_buy)
], remainder="drop")

# -------------------------
# TRAIN Selling-Price (regressor)
# -------------------------
X_price = df[price_features].copy()
y_price = df["price"].values

X_train_p, X_test_p, y_train_p, y_test_p = train_test_split(X_price, y_price, test_size=0.2, random_state=42)
X_train_p_t = pre_price.fit_transform(X_train_p)
X_test_p_t = pre_price.transform(X_test_p)

xgb_reg = xgb.XGBRegressor(n_estimators=250, learning_rate=0.05, max_depth=6, random_state=42, verbosity=0, n_jobs=2)
print("\nTraining selling-price model...")
xgb_reg.fit(X_train_p_t, y_train_p)

y_pred_p = xgb_reg.predict(X_test_p_t)
mae_p = mean_absolute_error(y_test_p, y_pred_p)
rmse_p = float(np.sqrt(mean_squared_error(y_test_p, y_pred_p)))
r2_p = r2_score(y_test_p, y_pred_p)
print("Selling Price model metrics -> MAE:", mae_p, "RMSE:", rmse_p, "R2:", r2_p)

# Save
os.makedirs(MODELS_DIR, exist_ok=True)
joblib.dump(pre_price, os.path.join(MODELS_DIR, "preprocessor_price.joblib"))
joblib.dump(xgb_reg, os.path.join(MODELS_DIR, "xgb_price.joblib"))

# -------------------------
# TRAIN Buying-Price (regressor)
# -------------------------
# Ensure all buyprice_features exist
missing = [c for c in buyprice_features if c not in df.columns]
if missing:
    raise SystemExit(f"Missing columns for buy-price: {missing}")

X_buyprice = df[buyprice_features].copy()
y_buyprice = df["buying_price"].values

X_train_bp, X_test_bp, y_train_bp, y_test_bp = train_test_split(X_buyprice, y_buyprice, test_size=0.2, random_state=42)
X_train_bp_t = pre_buyprice.fit_transform(X_train_bp)
X_test_bp_t = pre_buyprice.transform(X_test_bp)

xgb_buyreg = xgb.XGBRegressor(n_estimators=250, learning_rate=0.05, max_depth=6, random_state=42, verbosity=0, n_jobs=2)
print("\nTraining buying-price model...")
xgb_buyreg.fit(X_train_bp_t, y_train_bp)

y_pred_bp = xgb_buyreg.predict(X_test_bp_t)
mae_bp = mean_absolute_error(y_test_bp, y_pred_bp)
rmse_bp = float(np.sqrt(mean_squared_error(y_test_bp, y_pred_bp)))
r2_bp = r2_score(y_test_bp, y_pred_bp)
print("Buying Price model metrics -> MAE:", mae_bp, "RMSE:", rmse_bp, "R2:", r2_bp)

joblib.dump(pre_buyprice, os.path.join(MODELS_DIR, "preprocessor_buyprice.joblib"))
joblib.dump(xgb_buyreg, os.path.join(MODELS_DIR, "xgb_buyprice.joblib"))

# -------------------------
# TRAIN Purchase-Probability (classifier)
# -------------------------
X_buy = df[purchase_features].copy()
y_buy = df["bought"].values

X_train_b, X_test_b, y_train_b, y_test_b = train_test_split(X_buy, y_buy, test_size=0.2, random_state=42)
X_train_b_t = pre_buy.fit_transform(X_train_b)
X_test_b_t = pre_buy.transform(X_test_b)

xgb_clf = xgb.XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=5, use_label_encoder=False, eval_metric="logloss", random_state=42, verbosity=0, n_jobs=2)
print("\nTraining purchase-probability classifier...")
xgb_clf.fit(X_train_b_t, y_train_b)

y_pred_b = xgb_clf.predict(X_test_b_t)
y_prob_b = xgb_clf.predict_proba(X_test_b_t)[:, 1]
acc_b = accuracy_score(y_test_b, y_pred_b)
roc_b = roc_auc_score(y_test_b, y_prob_b)
print("Purchase classifier metrics -> Accuracy:", acc_b, "ROC-AUC:", roc_b)

joblib.dump(pre_buy, os.path.join(MODELS_DIR, "preprocessor_buy.joblib"))
joblib.dump(xgb_clf, os.path.join(MODELS_DIR, "xgb_buy.joblib"))

# -------------------------
# SAVE METRICS & FINISH
# -------------------------
metrics = {
    "sell_mae": float(mae_p), "sell_rmse": float(rmse_p), "sell_r2": float(r2_p),
    "buy_mae": float(mae_bp), "buy_rmse": float(rmse_bp), "buy_r2": float(r2_bp),
    "clf_acc": float(acc_b), "clf_roc": float(roc_b)
}
with open(METRICS_PATH, "w") as f:
    json.dump(metrics, f, indent=2)

print("\nAll models trained and saved in 'models/'. Metrics:")
print(json.dumps(metrics, indent=2))
print("Done.")
