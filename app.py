import json
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Credit Card Fraud Detection Dashboard",
    page_icon="🛡️",
    layout="wide"
)

# Load saved model, scaler, and real evaluation files
model = joblib.load("fraud_model.pkl")
scaler = joblib.load("scaler.pkl")
with open("metrics.json", "r") as f:
    metrics = json.load(f)
fi_df = pd.read_csv("feature_importance.csv")
thresh_df = pd.read_csv("threshold_stats.csv")

winner_name = metrics["winner"]
dataset_info = metrics["dataset"]

# Header
st.title("🛡️ Credit Card Fraud Detection Dashboard")
st.caption(
    f"Active Model: **{winner_name}**  |  Dataset: **{dataset_info['total']:,}** transactions "
    f"(**{dataset_info['fraud']}** fraud / **{dataset_info['fraud']/dataset_info['total']*100:.2f}%**)"
)

# Sidebar controls + live real-world impact readout
st.sidebar.header("Detection Settings")
cutoff_percent = st.sidebar.slider(
    "Fraud Alert Cutoff (%)",
    min_value=10,
    max_value=90,
    value=50,
    step=5,
    help="Lower value catches more fraud (more alerts). Higher value reduces false alarms."
)
cutoff = cutoff_percent / 100

current_row = thresh_df[thresh_df["Cutoff (%)"] == cutoff_percent].iloc[0]
st.sidebar.markdown("### Live Impact (Unseen Test Set)")
st.sidebar.metric("Frauds Caught", f"{int(current_row['Frauds Caught'])} / {dataset_info['test_fraud']}")
st.sidebar.metric("False Alarms", int(current_row["False Alarms"]))
st.sidebar.metric("Recall / Precision", f"{current_row['Recall (%)']}% / {current_row['Precision (%)']}%")
st.sidebar.caption(f"F1 Score at {cutoff_percent}% cutoff: **{current_row['F1 (%)']}%**")

# Helper function to score transactions safely
def check_transactions(df):
    features = df.copy()
    for col in ["Class", "Actual_Class"]:
        if col in features.columns:
            features = features.drop(col, axis=1)

    needed = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
    missing = [c for c in needed if c not in features.columns]
    if missing:
        return None, None, missing

    features = features[needed].copy()
    features[["Time", "Amount"]] = scaler.transform(features[["Time", "Amount"]])
    risks = model.predict_proba(features)[:, 1]
    preds = ["Suspicious" if r >= cutoff else "Safe" for r in risks]
    return risks, preds, []

# 4 Dashboard Tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "Test a Transaction",
    "Batch CSV Checker",
    "Model Comparison",
    "Fraud Insights"
])

# --- TAB 1: Single Transaction Check ---
with tab1:
    st.subheader("Test an Unseen Transaction")
    samples = pd.read_csv("sample_transactions.csv")
    labels = [
        f"Transaction #{i + 1} — Amount: ${row['Amount']:.2f}"
        for i, row in samples.iterrows()
    ]
    choice = st.selectbox("Pick a real test transaction (never seen during training):", labels)
    selected_row = samples.iloc[[labels.index(choice)]]

    if st.button("Check Transaction", type="primary"):
        risks, preds, missing = check_transactions(selected_row)
        risk_pct = float(risks[0] * 100)
        result = preds[0]
        actual = "Fraud" if int(selected_row["Actual_Class"].iloc[0]) == 1 else "Normal"

        c1, c2, c3 = st.columns(3)
        c1.metric("Prediction", result)
        c2.metric("Fraud Risk Score", f"{risk_pct:.1f}%")
        c3.metric("Actual Label", actual)

        if result == "Suspicious":
            st.error(f"🚨 Flagged as SUSPICIOUS (above your {cutoff_percent}% cutoff).")
        else:
            st.success(f"✅ Cleared as SAFE (below your {cutoff_percent}% cutoff).")

        st.progress(min(int(risk_pct), 100))

# --- TAB 2: Batch CSV Upload ---
with tab2:
    st.subheader("Check Multiple Transactions (CSV Upload)")
    st.write("Upload a CSV with transaction columns — you can test with **`sample_transactions.csv`**.")
    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            risks, preds, missing = check_transactions(df)

            if missing:
                st.warning(f"This file is missing required columns: {', '.join(missing[:6])}")
            else:
                results_df = df.copy()
                results_df["Risk (%)"] = (risks * 100).round(2)
                results_df["Prediction"] = preds

                total_rows = len(results_df)
                suspicious_count = int((results_df["Prediction"] == "Suspicious").sum())
                safe_count = total_rows - suspicious_count

                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Total Checked", total_rows)
                k2.metric("Safe", safe_count)
                k3.metric("Suspicious", suspicious_count)
                k4.metric("Flagged Rate", f"{suspicious_count / total_rows * 100:.1f}%")

                st.bar_chart(results_df["Prediction"].value_counts())
                st.dataframe(
                    results_df[["Time", "Amount", "Risk (%)", "Prediction"]]
                    .sort_values("Risk (%)", ascending=False)
                    .head(50),
                    use_container_width=True
                )

                csv_out = results_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Download Checked Results (CSV)",
                    data=csv_out,
                    file_name="fraud_check_results.csv",
                    mime="text/csv"
                )
        except Exception as e:
            st.error(f"Could not read that CSV file: {e}")

# --- TAB 3: Model Comparison ---
with tab3:
    st.subheader("3-Model Comparison on Unseen Test Data")
    d1, d2, d3 = st.columns(3)
    d1.metric("Total Transactions", f"{dataset_info['total']:,}")
    d2.metric("Normal", f"{dataset_info['normal']:,}")
    d3.metric("Fraud (0.17%)", f"{dataset_info['fraud']:,}")

    comp_rows = []
    for name, m in metrics["models"].items():
        comp_rows.append({
            "Model": f"{name} ⭐" if name == winner_name else name,
            "Frauds Caught": f"{m['tp']} / {m['tp'] + m['fn']}",
            "False Alarms": m["fp"],
            "Recall (%)": m["recall"],
            "Precision (%)": m["precision"],
            "F1 Score (%)": m["f1"],
            "AUC (%)": m["roc_auc"],
        })
    comp_df = pd.DataFrame(comp_rows)
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    st.markdown("#### F1 Score & AUC Comparison")
    chart_df = pd.DataFrame({
        "F1 Score (%)": [m["f1"] for m in metrics["models"].values()],
        "AUC (%)": [m["roc_auc"] for m in metrics["models"].values()],
    }, index=list(metrics["models"].keys()))
    st.bar_chart(chart_df)

    win = metrics["models"][winner_name]
    st.markdown(f"#### Confusion Matrix Breakdown — {winner_name}")
    cm1, cm2, cm3, cm4 = st.columns(4)
    cm1.metric("Normal Cleared", f"{win['tn']:,}")
    cm2.metric("False Alarms", win["fp"])
    cm3.metric("Frauds Missed", win["fn"])
    cm4.metric("Frauds Caught", win["tp"])

# --- TAB 4: Fraud Insights & Cutoff Trade-Off ---
with tab4:
    st.subheader("Top 10 Fraud Signals")
    st.write(f"These columns influenced **{winner_name}** the most when flagging suspicious payments.")
    st.bar_chart(fi_df.set_index("Feature")["Importance (%)"])

    st.markdown("#### Cutoff Trade-Off: Frauds Caught vs. False Alarms")
    st.write("Use the sidebar slider to see how moving the cutoff changes the real test-set results.")
    tradeoff_chart = thresh_df.set_index("Cutoff (%)")[["Frauds Caught", "False Alarms"]]
    st.line_chart(tradeoff_chart)
    st.dataframe(thresh_df, use_container_width=True, hide_index=True)