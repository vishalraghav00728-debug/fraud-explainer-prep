import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, precision_score, recall_score, confusion_matrix
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("creditcard.csv")
X = df.drop("Class", axis=1)
y = df["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = LogisticRegression(class_weight="balanced", max_iter=1000)
model.fit(X_train_scaled, y_train)

# Instead of predict() (which uses 0.5 cutoff), get raw probabilities
y_probs = model.predict_proba(X_test_scaled)[:, 1]

# Compute precision/recall at every possible threshold
precisions, recalls, thresholds = precision_recall_curve(y_test, y_probs)

# Try a few specific thresholds and compare
print(f"{'Threshold':>10} {'Precision':>10} {'Recall':>10} {'Flagged':>10}")
for t in [0.5, 0.7, 0.8, 0.9, 0.95, 0.99]:
    y_pred_t = (y_probs >= t).astype(int)
    p = precision_score(y_test, y_pred_t, zero_division=0)
    r = recall_score(y_test, y_pred_t)
    flagged = y_pred_t.sum()
    print(f"{t:>10} {p:>10.3f} {r:>10.3f} {flagged:>10}")

# Pick one threshold to use going forward — adjust based on what the table shows
CHOSEN_THRESHOLD = 0.95
y_pred_final = (y_probs >= CHOSEN_THRESHOLD).astype(int)
tn, fp, fn, tp = confusion_matrix(y_test, y_pred_final).ravel()
print(f"\nAt threshold {CHOSEN_THRESHOLD}:")
print(f"True positives: {tp}, False positives: {fp}, False negatives: {fn}")

# Save flagged transactions at the chosen threshold
X_test_reset = X_test.reset_index(drop=True)
flagged = X_test_reset[pd.Series(y_pred_final) == 1].copy()
flagged["true_label"] = y_test.reset_index(drop=True)[pd.Series(y_pred_final) == 1].values
flagged["fraud_probability"] = y_probs[y_pred_final == 1]
flagged.to_csv("flagged_transactions.csv", index=False)
print(f"Saved {len(flagged)} flagged transactions to flagged_transactions.csv")