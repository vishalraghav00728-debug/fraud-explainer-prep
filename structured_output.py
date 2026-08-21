from google import genai
from google.genai import types
import json

client = genai.Client()

response = client.models.generate_content(
    model="gemini-3.6-flash",
    contents="Explain why a $15,000 transaction from an unfamiliar location at 3am looks suspicious.",
    config=types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema={
            "type": "object",
            "properties": {
                "risk_level": {"type": "string", "enum": ["low", "medium", "high"]},
                "reasons": {"type": "array", "items": {"type": "string"}},
                "explanation": {"type": "string"}
            },
            "required": ["risk_level", "reasons", "explanation"]
        }
    )
)

result = json.loads(response.text)
print(json.dumps(result, indent=2))