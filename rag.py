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

def _retrieve(question: str, k: int):
  results = vectorstore.similarity_search_with_relevance_scores(question, k=k)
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
  response = llm.invoke(prompt)
  return response.text, sources

def stream_answer(question: str, k: int = 3):
  prompt, sources = _retrieve(question, k)
  yield {"type": "sources", "data": sources}  # 출처를 먼저 보내고
  for chunk in llm.stream(prompt):            # 답변은 조각조각
    if chunk.text:
      yield {"type": "token", "data": chunk.text}