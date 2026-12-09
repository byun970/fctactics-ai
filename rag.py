import os
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_chroma import Chroma

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

# 서버가 켜질 때 한 번만 준비 (요청마다 만들면 느려요)
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001",google_api_key=api_key)
vectorstore = Chroma(persist_directory="chroma_db", embedding_function=embeddings)
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", google_api_key=api_key)

PROMPT = """아래 문서만 참고해서 답해. 문서에 없는 내용이면 '모르겠습니다'라고 답해.
답변 끝에 참고한 문서 번호를 [1]처럼 적어.

[문서]
{context}

[질문]
{question}"""

MIN_SCORE = 0.55  # 이보다 낮은 문서는 관련 없다고 보고 버림 (측정: 무관 ≤0.50, 관련 ≥0.62)
NO_DOC_MESSAGE = "팀 전술 노트에서 관련 내용을 찾지 못했어요. 포메이션, 빌드업, 압박, 세트피스 같은 전술을 물어봐 주세요!"

def _retrieve(question: str, k: int):
  results = vectorstore.similarity_search_with_relevance_scores(question, k=k)
  results = [(doc, score) for doc, score in results if score >= MIN_SCORE]
  if not results:
    return None, []
  context = "\n\n".join(
    f"[{i}] {doc.page_content}" for i, (doc, _) in enumerate(results, 1)
  )
  sources = [
    {"source": doc.metadata["source"], "page": doc.metadata["page"], "score": round(score, 3)}
    for doc, score in results
  ]
  return PROMPT.format(context=context, question=question), sources

def answer(question: str, k: int = 3):
  prompt, sources = _retrieve(question, k)
  if prompt is None:
    return NO_DOC_MESSAGE, []
  response = llm.invoke(prompt)
  return response.text, sources

def stream_answer(question: str, k: int = 3):
  prompt, sources = _retrieve(question, k)
  yield {"type": "sources", "data": sources}
  if prompt is None:
    yield {"type": "token", "data": NO_DOC_MESSAGE}
    return
  for chunk in llm.stream(prompt):
    if chunk.text:
      yield {"type": "token", "data": chunk.text}