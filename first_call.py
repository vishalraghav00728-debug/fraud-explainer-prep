from google import genai

client = genai.Client()  # reads GOOGLE_API_KEY automatically

response = client.models.generate_content(
    model="gemini-3.6-flash",
    contents="In one sentence, explain what makes a credit card transaction look suspicious."
)

print(response.text)