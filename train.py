import json
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
)

print("1. Loading dataset...")
data = pd.read_csv("creditcard.csv")

X = data.drop("Class", axis=1)
y = data["Class"]
feature_names = list(X.columns)

# 80% training, 20% unseen testing (keep exact same fraud ratio)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Save 10 real unseen test rows for live demo testing (5 Normal + 5 Fraud)
test_with_labels = X_test.copy()
test_with_labels["Actual_Class"] = y_test
sample_normal = test_with_labels[test_with_labels["Actual_Class"] == 0].head(5)
sample_fraud = test_with_labels[test_with_labels["Actual_Class"] == 1].head(5)
pd.concat([sample_normal, sample_fraud]).to_csv("sample_transactions.csv", index=False)

# Scale Time and Amount to match the rest of the columns (fit on training only!)
scaler = StandardScaler()
X_train = X_train.copy()
X_test = X_test.copy()
X_train[["Time", "Amount"]] = scaler.fit_transform(X_train[["Time", "Amount"]])
X_test[["Time", "Amount"]] = scaler.transform(X_test[["Time", "Amount"]])

# How many normal rows per fraud row (used by XGBoost to focus on rare fraud)
normal_to_fraud_ratio = float((y_train == 0).sum() / (y_train == 1).sum())

print("2. Training Model 1: Logistic Regression...")
model_lr = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
model_lr.fit(X_train, y_train)

print("3. Training Model 2: Random Forest (15-30 seconds)...")
model_rf = RandomForestClassifier(
    n_estimators=50, class_weight="balanced", random_state=42, n_jobs=-1
)
model_rf.fit(X_train, y_train)

print("4. Training Model 3: XGBoost (10-20 seconds)...")
model_xgb = XGBClassifier(
    n_estimators=100,
    max_depth=5,
    learning_rate=0.1,
    scale_pos_weight=normal_to_fraud_ratio,
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1
)
model_xgb.fit(X_train, y_train)

models = {
    "Logistic Regression": model_lr,
    "Random Forest": model_rf,
    "XGBoost": model_xgb,
}

results = {}
best_name = None
best_f1 = -1.0
best_model = None
best_probs = None

for name, m in models.items():
    preds = m.predict(X_test)
    probs = m.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()

    prec = float(precision_score(y_test, preds, zero_division=0))
    rec = float(recall_score(y_test, preds, zero_division=0))
    f1 = float(f1_score(y_test, preds, zero_division=0))
    auc = float(roc_auc_score(y_test, probs))

    results[name] = {
        "precision": round(prec * 100, 2),
        "recall": round(rec * 100, 2),
        "f1": round(f1 * 100, 2),
        "roc_auc": round(auc * 100, 2),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }

    print(f"\n--- {name} ---")
    print(f"Frauds caught: {tp} / {tp + fn}  |  False alarms: {fp}")
    print(f"Recall: {rec:.2%}  |  Precision: {prec:.2%}  |  F1: {f1:.2%}  |  AUC: {auc:.2%}")

    if f1 > best_f1:
        best_f1 = f1
        best_name = name
        best_model = m
        best_probs = probs

# Save winning model and scaler
joblib.dump(best_model, "fraud_model.pkl")
joblib.dump(scaler, "scaler.pkl")

# Save real metrics + dataset summary for the dashboard
metrics_data = {
    "dataset": {
        "total": int(len(data)),
        "normal": int((y == 0).sum()),
        "fraud": int((y == 1).sum()),
        "test_total": int(len(y_test)),
        "test_fraud": int((y_test == 1).sum()),
    },
    "winner": best_name,
    "models": results,
}
with open("metrics.json", "w") as f:
    json.dump(metrics_data, f, indent=2)

# Save Top 10 fraud signals (feature importance)
if hasattr(best_model, "feature_importances_"):
    importances = best_model.feature_importances_
else:
    importances = np.abs(best_model.coef_[0])

fi_df = (
    pd.DataFrame({"Feature": feature_names, "Importance": importances})
    .sort_values("Importance", ascending=False)
    .head(10)
)
fi_df["Importance (%)"] = (fi_df["Importance"] / importances.sum() * 100).round(2)
fi_df[["Feature", "Importance (%)"]].to_csv("feature_importance.csv", index=False)

# Save real trade-off numbers for every cutoff slider value (10% to 90%)
rows = []
for pct in range(10, 95, 5):
    t = pct / 100
    preds_t = (best_probs >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, preds_t).ravel()
    rows.append({
        "Cutoff (%)": pct,
        "Frauds Caught": int(tp),
        "Frauds Missed": int(fn),
        "False Alarms": int(fp),
        "Recall (%)": round(recall_score(y_test, preds_t, zero_division=0) * 100, 2),
        "Precision (%)": round(precision_score(y_test, preds_t, zero_division=0) * 100, 2),
        "F1 (%)": round(f1_score(y_test, preds_t, zero_division=0) * 100, 2),
    })
pd.DataFrame(rows).to_csv("threshold_stats.csv", index=False)

print(f"\nDONE! Winner saved: {best_name} (F1: {best_f1:.2%})")
print("Saved: fraud_model.pkl, scaler.pkl, metrics.json, feature_importance.csv, threshold_stats.csv")