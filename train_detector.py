import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, confusion_matrix
from sklearn.preprocessing import StandardScaler

# Load data
df = pd.read_csv("creditcard.csv")

X = df.drop("Class", axis=1)
y = df["Class"]

# Step 2: split into train and test, stratified so both sets keep the same fraud ratio
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale features (logistic regression performs better on scaled data)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Step 3: train with class_weight="balanced" so rare fraud cases aren't ignored
model = LogisticRegression(class_weight="balanced", max_iter=1000)
model.fit(X_train_scaled, y_train)

# Step 4: evaluate on the held-out test set
y_pred = model.predict(X_test_scaled)

precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

print(f"Precision: {precision:.3f}  (of flagged transactions, how many were really fraud)")
print(f"Recall: {recall:.3f}  (of all real fraud, how much did we catch)")
print(f"True positives: {tp}, False positives: {fp}, False negatives: {fn}, True negatives: {tn}")

# Save the flagged test-set transactions for the explanation step
X_test_reset = X_test.reset_index(drop=True)
flagged = X_test_reset[pd.Series(y_pred) == 1].copy()
flagged["true_label"] = y_test.reset_index(drop=True)[pd.Series(y_pred) == 1].values
flagged.to_csv("flagged_transactions.csv", index=False)
print(f"\nSaved {len(flagged)} flagged transactions to flagged_transactions.csv")