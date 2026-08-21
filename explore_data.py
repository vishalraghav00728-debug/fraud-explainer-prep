import pandas as pd

# Load the dataset
df = pd.read_csv("creditcard.csv")

# Basic stats
total_rows = len(df)
fraud_count = df["Class"].sum()
normal_count = total_rows - fraud_count
avg_amount = df["Amount"].mean()

print(f"Total transactions: {total_rows}")
print(f"Fraudulent: {fraud_count}")
print(f"Normal: {normal_count}")
print(f"Average transaction amount: ${avg_amount:.2f}")

# Save top 10 highest-amount transactions to a new file
top_10 = df.nlargest(10, "Amount")
top_10.to_csv("top_10_transactions.csv", index=False)
print("Saved top 10 highest-amount transactions to top_10_transactions.csv")