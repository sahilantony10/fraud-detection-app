import pandas as pd

# Read the dataset
data = pd.read_csv("creditcard.csv")

# 1. Total rows and columns
print("Rows (transactions):", data.shape[0])
print("Columns:", data.shape[1])

# 2. Check for blank/missing values
print("\nMissing values:", data.isnull().sum().sum())

# 3. Count Normal (0) vs Fraud (1)
counts = data["Class"].value_counts()
normal = counts[0]
fraud = counts[1]
fraud_percent = (fraud / len(data)) * 100

print("\nNormal transactions:", normal)
print("Fraud transactions:", fraud)
print(f"Fraud percentage: {fraud_percent:.2f}%")

# 4. Transaction amount summary
print("\nSmallest amount:", data["Amount"].min())
print("Average amount:", round(data["Amount"].mean(), 2))
print("Largest amount:", data["Amount"].max())