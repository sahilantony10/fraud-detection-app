# Credit Card Fraud Detection App

A machine learning web app that flags suspicious credit card transactions and shows a live fraud risk score (0–100%). Built with Python, Scikit-learn, and Streamlit.

## Problem & Data
- Dataset: Credit Card Fraud Detection (Kaggle, **284,807** transactions).
- Class imbalance: **284,315 normal** vs. **492 fraud (0.17%)**.
- Plain accuracy is misleading on rare fraud data (guessing "Normal" every time gives 99.83% accuracy with zero frauds caught), so models are compared using **Recall**, **Precision**, and **F1 Score**.

## Model Comparison (Unseen Test Set)
| Model | F1 Score | Notes |
|---|---|---|
| Logistic Regression (Baseline) | 11.44% | Too many false alarms |
| **Random Forest (Selected)** | **83.24%** | Caught **72 / 98** frauds (**73.47% Recall**) with only **3 false alarms** (**96.00% Precision**) |

## Features
- Test real unseen sample transactions with Safe / Suspicious alerts and risk score bar.
- Adjustable **Fraud Alert Cutoff** slider to balance catching more fraud vs. fewer false alarms.
- Upload a CSV file to check multiple transactions at once, view a chart, and download the results.

## How to Run Locally
```bash
pip install -r requirements.txt
python -m streamlit run app.py