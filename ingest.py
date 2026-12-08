import os
import shutil
from pathlib import Path
from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

load_dotenv()

# 0. 기존 DB 삭제 (중복 저장 방지)
shutil.rmtree("chroma_db", ignore_errors=True)

# 1. 문서 읽기
docs = []
for pdf_path in Path("data").glob("*.pdf"):
  reader = PdfReader(pdf_path)
  for i, page in enumerate(reader.pages):
    text = page.extract_text()
    if text.strip():
      docs.append(Document(
        page_content = text,
        metadata={"source": pdf_path.name, "page": i+1},
      ))
print(f"페이지 {len(docs)}개 읽음")

# 2. 청킹 (문서 자르기)
splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=30)
chunks = splitter.split_documents(docs)
print(f"청크 {len(chunks)}개로 나눔")
for c in chunks:
  print("---", c.page_content)

# 3. 임베딩 + Chroma에 저장
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001", google_genai_api_key=os.getenv("GEMINI_API_KEY"))
Chroma.from_documents(chunks, embeddings, persist_directory="chroma_db")
print("저장 완료")