from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client()

response = client.models.generate_content(
  model="gemini-3.5-flash-lite",
  contents="4-3-3 포메이션의 장점은 뭐야?",
  config=types.GenerateContentConfig(
    system_instruction="너는 축구 전술 전문가야. 한국어로 3문장 이내로 답해.",
    temperature=1.5
  ),
)

print(response.text)
print(response.usage_metadata)