import os
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_chroma import Chroma

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001", google_genai_api_key=api_key)
vectorstore = Chroma(persist_directory="chroma_db", embedding_function=embeddings)
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0, google_api_key=api_key)

question = input("질문: ")

# 검색 (2단계의 유사도 계산을 Chroma가 대신 해줌)
results = vectorstore.similarity_search_with_relevance_scores(question, k=3)
for doc, score in results:
  print(f"{score:.3f} | {doc.page_content[:40]}...")

context = "\n\n".join(
  f"[{i}] {doc.page_content}" for i, (doc, _) in enumerate(results, 1)
)
prompt = f"""아래 문서만 참고해서 답해. 문서에 없는 내용이면 '모르겠습니다'라고 답해. 답변 끝에 참고한 문서 번호를 [1]처럼 적어.

[문서]
{context}

[질문]
{question}"""

answer = llm.invoke(prompt)
print("\n답변:", answer.text)

print("\n출처:")
for i, (doc, score) in enumerate(results, 1):
  print(f"[{i}] {doc.metadata['source']} {doc.metadata['page']}페이지 (유사도 {score:.2f})")