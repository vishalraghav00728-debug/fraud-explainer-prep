import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from google import genai
import chromadb
import glob
import os

st.set_page_config(page_title="AI Risk Manager - Fraud Explainer", layout="wide")

@st.cache_resource
def load_pipeline():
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

    chroma_client = chromadb.Client()
    collection = chroma_client.create_collection(name="fraud_policies")
    for filepath in glob.glob("policy_docs/*.txt"):
        with open(filepath) as f:
            text = f.read()
        embedding = client.models.embed_content(model="gemini-embedding-001", contents=text).embeddings[0].values
        collection.add(ids=[os.path.basename(filepath)], embeddings=[embedding], documents=[text])

    return client, model, scaler, collection, feature_names, X_test.reset_index(drop=True), y_test.reset_index(drop=True), X_test_scaled

client, model, scaler, collection, feature_names, X_test, y_test, X_test_scaled = load_pipeline()
coefs = model.coef_[0]

def retrieve_policy(query_text, top_k=1):
    query_embedding = client.models.embed_content(model="gemini-embedding-001", contents=query_text).embeddings[0].values
    results = collection.query(query_embeddings=[query_embedding], n_results=top_k)
    return results["documents"][0]

def explain_transaction(idx):
    row_scaled = X_test_scaled[idx]
    prob = model.predict_proba(row_scaled.reshape(1, -1))[0][1]
    contributions = coefs * row_scaled
    top_i = np.argsort(np.abs(contributions))[::-1][:3]
    top_features = [(feature_names[i], contributions[i]) for i in top_i]
    feature_desc = "; ".join([f"{name} (contribution: {c:+.2f})" for name, c in top_features])

    amount = X_test.iloc[idx]["Amount"]
    hour = int((X_test.iloc[idx]["Time"] % 86400) // 3600)

    signals = (
        f"Transaction amount: ${amount:.2f}, occurred at hour {hour}:00, model fraud probability: {prob:.2f}. "
        f"Top contributing model features: {feature_desc}. "
        f"Note: V1-V28 are anonymized PCA components with no literal real-world meaning."
    )
    retrieved = retrieve_policy(signals)
    prompt = f"""Given this transaction: {signals}

Relevant policy: {retrieved[0]}

Explain in 2-3 sentences why the model likely flagged this transaction, based on the contributing features. If top features are anonymized (V-prefixed), describe them as "an unusual behavioral pattern" rather than inventing a real-world cause. Only cite the policy if amount/timing was genuinely a top factor."""
    response = client.models.generate_content(model="gemini-3.6-flash", contents=prompt)
    return prob, response.text

st.title("🛡️ AI Risk Manager — Fraud Explainer")
st.caption("Detects suspicious transactions and explains *why*, grounded in real model signals and policy.")

threshold = st.slider("Fraud probability threshold", 0.5, 0.99, 0.95, 0.01)

st.subheader("Explain a transaction")
selected_idx = st.selectbox("Pick a test transaction to analyze", range(20))

if st.button("Analyze"):
    with st.spinner("Scoring and generating explanation..."):
        prob, explanation = explain_transaction(selected_idx)
    st.metric("Fraud probability", f"{prob:.2%}")
    st.write("**Explanation:**", explanation)
    true_label = y_test.iloc[selected_idx]
    st.write(f"**Actual label:** {'🚩 Fraud' if true_label == 1 else '✅ Not fraud'}")

st.subheader("Live results table")
y_probs_sample = model.predict_proba(X_test_scaled[:50])[:, 1]
results_df = pd.DataFrame({
    "Amount": X_test["Amount"][:50],
    "Fraud probability": y_probs_sample,
    "Predicted": (y_probs_sample >= threshold).astype(int),
    "Actual": y_test[:50].values
})
results_df["Correct"] = results_df["Predicted"] == results_df["Actual"]
st.dataframe(results_df, use_container_width=True)