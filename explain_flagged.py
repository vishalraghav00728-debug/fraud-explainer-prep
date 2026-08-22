from google import genai
import chromadb
import glob
import os
import pandas as pd

client = genai.Client()
chroma_client = chromadb.Client()
collection = chroma_client.create_collection(name="fraud_policies")

# Index policy documents (same as Week 3)
for filepath in glob.glob("policy_docs/*.txt"):
    with open(filepath) as f:
        text = f.read()
    embedding = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text
    ).embeddings[0].values
    collection.add(
        ids=[os.path.basename(filepath)],
        embeddings=[embedding],
        documents=[text]
    )

def retrieve_policy(query_text, top_k=1):
    query_embedding = client.models.embed_content(
        model="gemini-embedding-001",
        contents=query_text
    ).embeddings[0].values
    results = collection.query(query_embeddings=[query_embedding], n_results=top_k)
    return results["documents"][0]

# Load real flagged transactions from your trained detector
flagged = pd.read_csv("flagged_transactions.csv")

# Look at the first 3 flagged transactions
for i, row in flagged.head(3).iterrows():
    hour_of_day = int((row["Time"] % 86400) // 3600)  # seconds since start -> hour of day
    signals = (
        f"Transaction amount: ${row['Amount']:.2f}, "
        f"occurred at hour {hour_of_day}:00, "
        f"model-assigned fraud probability: {row['fraud_probability']:.2f}, "
        f"actual label: {'fraud' if row['true_label'] == 1 else 'not fraud'}"
    )

    retrieved_docs = retrieve_policy(signals)

    prompt = f"""Given this transaction: {signals}

Relevant policy: {retrieved_docs[0]}

Explain in 2-3 sentences why this transaction was flagged by the model, citing the specific policy rule where relevant."""

    response = client.models.generate_content(model="gemini-3.6-flash", contents=prompt)

    print(f"--- Flagged transaction {i} ---")
    print(f"Signals: {signals}")
    print(f"Explanation: {response.text}")
    print()