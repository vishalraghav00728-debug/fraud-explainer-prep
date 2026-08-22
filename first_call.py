from google import genai

client = genai.Client() 

response = client.models.generate_content(
    model="gemini-3.6-flash",
    contents="In one sentence, explain what makes a credit card transaction look suspicious."
)

print(response.text)