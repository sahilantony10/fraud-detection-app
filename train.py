import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix

print("1. Loading data...")
data = pd.read_csv("creditcard.csv")

# Split into inputs (X) and the answer column (y: 0=Normal, 1=Fraud)
X = data.drop("Class", axis=1)
y = data["Class"]

# 80% for learning, 20% for testing (keep the same fraud % in both)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Save a small real test sample for our web app later (5 Normal + 5 Fraud)
test_with_labels = X_test.copy()
test_with_labels["Actual_Class"] = y_test
sample_normal = test_with_labels[test_with_labels["Actual_Class"] == 0].head(5)
sample_fraud = test_with_labels[test_with_labels["Actual_Class"] == 1].head(5)
pd.concat([sample_normal, sample_fraud]).to_csv("sample_transactions.csv", index=False)

# Make Time and Amount numbers sit on a fair scale (just like V1..V28)
scaler = StandardScaler()
X_train = X_train.copy()
X_test = X_test.copy()
X_train[["Time", "Amount"]] = scaler.fit_transform(X_train[["Time", "Amount"]])
X_test[["Time", "Amount"]] = scaler.transform(X_test[["Time", "Amount"]])

# Model 1: Simple baseline (class_weight tells it to pay extra attention to rare fraud)
print("2. Training Model 1: Logistic Regression...")
model_lr = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
model_lr.fit(X_train, y_train)

# Model 2: Stronger model (50 small decision trees voting together)
print("3. Training Model 2: Random Forest (may take 15-30 seconds)...")
model_rf = RandomForestClassifier(
    n_estimators=50, class_weight="balanced", random_state=42, n_jobs=-1
)
model_rf.fit(X_train, y_train)

# Test both models on unseen test data
def check_model(name, model):
    preds = model.predict(X_test)
    precision = precision_score(y_test, preds)
    recall = recall_score(y_test, preds)
    f1 = f1_score(y_test, preds)
    tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()

    print(f"\n--- {name} ---")
    print(f"Real frauds caught: {tp} out of {tp + fn}")
    print(f"False alarms (normal marked as fraud): {fp}")
    print(f"Recall:    {recall:.2%}")
    print(f"Precision: {precision:.2%}")
    print(f"F1 Score:  {f1:.2%}")
    return f1

f1_lr = check_model("Logistic Regression", model_lr)
f1_rf = check_model("Random Forest", model_rf)

# Save the winner + scaler so our web app can reuse them
if f1_rf >= f1_lr:
    winner_name, winner_model = "Random Forest", model_rf
else:
    winner_name, winner_model = "Logistic Regression", model_lr

joblib.dump(winner_model, "fraud_model.pkl")
joblib.dump(scaler, "scaler.pkl")
print(f"\nWinner saved as fraud_model.pkl: {winner_name}")