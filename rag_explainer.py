from google import genai
import chromadb
import glob
import os

client = genai.Client()
chroma_client = chromadb.Client()
collection = chroma_client.create_collection(name="fraud_policies")

# Step 3: embed and index the policy documents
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
print(f"Documents in collection: {collection.count()}")
# Step 4: retrieve relevant policy for a flagged transaction
def retrieve_policy(query_text, top_k=1):
    query_embedding = client.models.embed_content(
    model="gemini-embedding-001",
    contents=query_text
).embeddings[0].values
    results = collection.query(query_embeddings=[query_embedding], n_results=top_k)
    return results["documents"][0]

# Step 5: combine retrieval with generation
transaction_signals = "Account had a $9,000 transaction at 3am, account's average is $85.50"
retrieved_docs = retrieve_policy(transaction_signals)

prompt = f"""Given this transaction: {transaction_signals}

Relevant policy: {retrieved_docs[0]}

Explain in 2-3 sentences why this transaction is flagged, citing the specific policy rule."""

response = client.models.generate_content(model="gemini-3.6-flash", contents=prompt)
print(response.text)