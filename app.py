import streamlit as st
import pandas as pd
import joblib

# Page setup
st.set_page_config(page_title="Credit Card Fraud Detector", page_icon="🛡️", layout="centered")
st.title("Credit Card Fraud Detection App")
st.write("Check individual transactions or upload a CSV file to flag suspicious activity.")

# Load the saved AI model and scaler
model = joblib.load("fraud_model.pkl")
scaler = joblib.load("scaler.pkl")

# Sidebar slider to adjust how strict the detector is
st.sidebar.header("Detection Settings")
cutoff_percent = st.sidebar.slider(
    "Fraud Alert Cutoff (%)",
    min_value=10,
    max_value=90,
    value=50,
    step=5,
    help="Lower value catches more fraud (more alerts). Higher value gives fewer false alarms."
)
cutoff = cutoff_percent / 100

def check_transactions(df):
    features = df.copy()
    # Remove answer columns if present so the model doesn't cheat
    for col in ["Class", "Actual_Class"]:
        if col in features.columns:
            features = features.drop(col, axis=1)

    features[["Time", "Amount"]] = scaler.transform(features[["Time", "Amount"]])
    risks = model.predict_proba(features)[:, 1]
    predictions = ["Suspicious" if r >= cutoff else "Safe" for r in risks]
    return risks, predictions

# Two tabs: test one transaction OR upload a whole CSV file
tab1, tab2 = st.tabs(["Test a Sample Transaction", "Upload a CSV File"])

with tab1:
    samples = pd.read_csv("sample_transactions.csv")
    labels = [
        f"Transaction #{i + 1} — Amount: ${row['Amount']:.2f}"
        for i, row in samples.iterrows()
    ]
    choice = st.selectbox("Pick a real test transaction (unseen by the model):", labels)
    index = labels.index(choice)
    selected_row = samples.iloc[[index]]

    if st.button("Check Transaction"):
        risks, preds = check_transactions(selected_row)
        risk_pct = float(risks[0] * 100)
        result = preds[0]
        actual = "Fraud" if int(selected_row["Actual_Class"].iloc[0]) == 1 else "Normal"

        st.subheader("Result")
        if result == "Suspicious":
            st.error(f"🚨 SUSPICIOUS — Fraud Risk: {risk_pct:.1f}%")
        else:
            st.success(f"✅ SAFE — Fraud Risk: {risk_pct:.1f}%")

        st.progress(min(int(risk_pct), 100))
        st.caption(f"Actual label in dataset: **{actual}**  |  Current alert cutoff: **{cutoff_percent}%**")

with tab2:
    st.write("Upload a CSV with transaction columns (you can test with your **`sample_transactions.csv`** file!).")
    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        risks, preds = check_transactions(df)

        results_df = df.copy()
        results_df["Risk (%)"] = (risks * 100).round(2)
        results_df["Prediction"] = preds

        total_rows = len(results_df)
        suspicious_count = (results_df["Prediction"] == "Suspicious").sum()
        safe_count = total_rows - suspicious_count

        c1, c2, c3 = st.columns(3)
        c1.metric("Total Checked", total_rows)
        c2.metric("Safe", safe_count)
        c3.metric("Suspicious", suspicious_count)

        st.bar_chart(results_df["Prediction"].value_counts())
        st.dataframe(results_df[["Time", "Amount", "Risk (%)", "Prediction"]].head(50))

        csv_out = results_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Checked Results (CSV)",
            data=csv_out,
            file_name="fraud_check_results.csv",
            mime="text/csv"
        )