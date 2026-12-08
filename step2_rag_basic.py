import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client()

# 1. 문서 (나중에는 PDF에서 가져옴)
docs = [
  "우리 팀의 하이프레스 전술은 상대 진영에서 3명이 동시에 압박해 빌드업을 끊는다.",
  "우리 팀의 기본 포메이션은 4-2-3-1이며, 10번이 하프 스페이스를 공략한다.",
  "역습 상황에서는 윙어가 즉시 측면으로 벌려 공간을 만든다.",
  "세트피스 수비는 지역방어와 대인방어를 혼합한다."
]

# 2. 임베딩 함수
def embed(texts):
  result = client.models.embed_content(model="gemini-embedding-001", contents=texts)
  return np.array([e.values for e in result.embeddings])

doc_vectors = embed(docs)

# 3. 질문 임베딩
question = "상대가 롱볼로 나오면 어떻게 해?"
q_vector = embed([question])[0]

# 4. 코사인 유사도 계산
scores = doc_vectors @ q_vector / (np.linalg.norm(doc_vectors, axis=1) * np.linalg.norm(q_vector))
for doc, score in sorted(zip(docs, scores), key=lambda x: -x[1]):
  print(f"{score:.3f} | {doc}")

# 5. 상위 k개 문서를 골라서 프롬프트에 넣기
top_k = 2
top_idx = np.argsort(scores)[::-1][:top_k]
context = "\n".join(docs[i] for i in top_idx)

prompt = f"""아래 문서만 참고해서 답해. 문서에 없는 내용이면 '모르겠습니다'라고 답해.

[문서]
{context}

[질문]
{question}"""

# 6. LLM 답변
response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents=prompt,
    config=types.GenerateContentConfig(temperature=0),
)
print("\n답변:", response.text)