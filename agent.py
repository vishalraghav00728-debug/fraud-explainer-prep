from google import genai
import chromadb
import glob
import os

client = genai.Client()
chroma_client = chromadb.Client()
collection = chroma_client.create_collection(name="fraud_policies")

# Index the policy documents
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

def get_account_avg_spend(account_id: str) -> float:
    """Returns the average transaction amount for a given account ID."""
    fake_data = {"acc_123": 85.50, "acc_456": 12000.00}
    return fake_data.get(account_id, 0.0)

def retrieve_policy(query: str) -> str:
    """Searches fraud policy documents and returns the most relevant policy text for a given query about transaction risk."""
    query_embedding = client.models.embed_content(
        model="gemini-embedding-001",
        contents=query
    ).embeddings[0].values
    results = collection.query(query_embeddings=[query_embedding], n_results=1)
    return results["documents"][0][0]

chat = client.chats.create(
    model="gemini-3.6-flash",
    config={"tools": [get_account_avg_spend, retrieve_policy]}
)

# Step 3: a question needing both tools
response = chat.send_message(
    "Account acc_123 just had a $9,000 transaction at 3am. Is this flagged, and why?"
)
print("=== Question needing both tools ===")
print(response.text)
print()

# Step 4: a question needing only one tool (or none)
response2 = chat.send_message(
    "In general, what counts as a high-risk transaction location?"
)
print("=== Question needing only policy lookup ===")
print(response2.text)