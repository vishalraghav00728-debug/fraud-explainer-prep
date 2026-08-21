from google import genai

def get_account_avg_spend(account_id: str) -> float:
    """Returns the average transaction amount for a given account."""
    # In your real project this would query your dataset — hardcoded for now
    fake_data = {"acc_123": 85.50, "acc_456": 12000.00}
    return fake_data.get(account_id, 0.0)

client = genai.Client()
chat = client.chats.create(model="gemini-3.6-flash", config={"tools": [get_account_avg_spend]})

response = chat.send_message(
    "Account acc_123 just had a $9,000 transaction. Is that unusual for them, and why?"
)

print(response.text)