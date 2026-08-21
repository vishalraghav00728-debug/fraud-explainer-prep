import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from google import genai
import chromadb
import glob
import os

client = genai.Client()

df = pd.read_csv("creditcard.csv")
X = df.drop("Class", axis=1)
y = df["Class"]
feature_names = X.columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = LogisticRegression(class_weight="balanced", max_iter=1000)
model.fit(X_train_scaled, y_train)

y_probs = model.predict_proba(X_test_scaled)[:, 1]
THRESHOLD = 0.95
y_pred = (y_probs >= THRESHOLD).astype(int)
coefs = model.coef_[0]

# Set up policy retrieval (same as Week 3)
chroma_client = chromadb.Client()
collection = chroma_client.create_collection(name="fraud_policies")
for filepath in glob.glob("policy_docs/*.txt"):
    with open(filepath) as f:
        text = f.read()
    embedding = client.models.embed_content(model="gemini-embedding-001", contents=text).embeddings[0].values
    collection.add(ids=[os.path.basename(filepath)], embeddings=[embedding], documents=[text])

def retrieve_policy(query_text, top_k=1):
    query_embedding = client.models.embed_content(model="gemini-embedding-001", contents=query_text).embeddings[0].values
    results = collection.query(query_embeddings=[query_embedding], n_results=top_k)
    return results["documents"][0]

X_test_reset = X_test.reset_index(drop=True)
y_test_reset = y_test.reset_index(drop=True)
flagged_idx = np.where(y_pred == 1)[0][:3]

for idx in flagged_idx:
    row_scaled = X_test_scaled[idx]
    contributions = coefs * row_scaled
    top_i = np.argsort(np.abs(contributions))[::-1][:3]
    top_features = [(feature_names[i], contributions[i]) for i in top_i]
    feature_desc = "; ".join([f"{name} (contribution: {c:+.2f})" for name, c in top_features])

    amount = X_test_reset.iloc[idx]["Amount"]
    hour = int((X_test_reset.iloc[idx]["Time"] % 86400) // 3600)
    prob = y_probs[idx]
    true_label = y_test_reset.iloc[idx]

    signals = (
        f"Transaction amount: ${amount:.2f}, occurred at hour {hour}:00, model fraud probability: {prob:.2f}. "
        f"Top contributing model features: {feature_desc}. "
        f"Note: V1-V28 are anonymized PCA components with no literal real-world meaning, "
        f"but their magnitude shows how unusual this transaction's pattern was."
    )

    retrieved_docs = retrieve_policy(signals)

    prompt = f"""Given this transaction and model output: {signals}

Relevant policy: {retrieved_docs[0]}

Explain in 2-3 sentences why the model likely flagged this transaction, based on the actual contributing features listed. If the top features are anonymized (V-prefixed), describe them as "an unusual pattern in transaction behavior" rather than inventing a specific real-world cause. Only cite the policy rule if amount or timing was genuinely among the top contributing factors."""

    response = client.models.generate_content(model="gemini-3.6-flash", contents=prompt)

    print(f"--- Flagged transaction (test idx {idx}) ---")
    print(f"Signals: {signals}")
    print(f"Explanation: {response.text}")
    print(f"Actual label: {'FRAUD' if true_label == 1 else 'not fraud'}")
    print()