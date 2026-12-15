import os
import shutil
import sys
import time
from pathlib import Path
from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

load_dotenv()

DB_DIR = "chroma_db"
TMP_DIR = "chroma_db_new"   # 새 DB는 여기에 먼저 만들고, 성공했을 때만 DB_DIR과 바꾼다
OLD_DIR = "chroma_db_old"   # 교체 중 실패하면 되돌릴 백업
BATCH_SIZE = 20
RETRY_WAITS = [5, 15, 45]   # 임베딩 API가 한도·일시 오류로 실패하면 이만큼 쉬고 다시 시도

def log(msg: str):
  print(msg, flush=True)  # 배포 로그에서 진행 상황이 바로 보이도록 버퍼링하지 않는다

def swap_in_new_db():
  """새 DB로 교체한다. 중간에 실패하면 기존 DB를 되돌린다.

  폴더 이름 변경(os.replace)은 쓰지 않는다. Render처럼 레이어드 파일시스템에서는
  이미 있던 폴더의 이름을 바꾸면 'Invalid cross-device link'(EXDEV)로 실패하고,
  Windows에서는 Chroma가 연 파일 때문에 막힌다. DB는 작아서 복사해도 충분하다.
  """
  shutil.rmtree(OLD_DIR, ignore_errors=True)
  had_old = Path(DB_DIR).exists()
  if had_old:
    shutil.copytree(DB_DIR, OLD_DIR)  # 백업
  try:
    shutil.rmtree(DB_DIR, ignore_errors=True)
    shutil.copytree(TMP_DIR, DB_DIR)
  except Exception:
    shutil.rmtree(DB_DIR, ignore_errors=True)
    if had_old:
      shutil.copytree(OLD_DIR, DB_DIR)
    raise
  shutil.rmtree(OLD_DIR, ignore_errors=True)
  shutil.rmtree(TMP_DIR, ignore_errors=True)

def main():
  api_key = os.getenv("GEMINI_API_KEY")
  if not api_key:
    sys.exit("GEMINI_API_KEY가 없습니다. .env 또는 환경변수를 확인하세요.")

  # 1. 문서 읽기
  docs = []
  for pdf_path in sorted(Path("data").glob("*.pdf")):
    reader = PdfReader(pdf_path)
    for i, page in enumerate(reader.pages):
      text = page.extract_text()
      if text.strip():
        docs.append(Document(
          page_content=text,
          metadata={"source": pdf_path.name, "page": i + 1},
        ))
  if not docs:
    sys.exit("data/ 에서 읽을 PDF 텍스트를 찾지 못했습니다.")
  log(f"페이지 {len(docs)}개 읽음")

  # 2. 청킹 (문서 자르기)
  splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=30)
  chunks = splitter.split_documents(docs)
  log(f"청크 {len(chunks)}개로 나눔")

  # 3. 임베딩 + 새 DB에 저장 (기존 DB는 건드리지 않는다)
  embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001", google_api_key=api_key
  )
  shutil.rmtree(TMP_DIR, ignore_errors=True)
  store = Chroma(persist_directory=TMP_DIR, embedding_function=embeddings)

  for start in range(0, len(chunks), BATCH_SIZE):
    batch = chunks[start:start + BATCH_SIZE]
    for attempt in range(len(RETRY_WAITS) + 1):
      try:
        store.add_documents(batch)
        break
      except Exception as e:
        if attempt == len(RETRY_WAITS):
          shutil.rmtree(TMP_DIR, ignore_errors=True)
          sys.exit(f"임베딩 실패 (기존 {DB_DIR}는 그대로 유지): {e}")
        wait = RETRY_WAITS[attempt]
        log(f"임베딩 오류, {wait}초 후 재시도 ({attempt + 1}/{len(RETRY_WAITS)}): {e}")
        time.sleep(wait)
    log(f"임베딩 {min(start + BATCH_SIZE, len(chunks))}/{len(chunks)}")

  # 4. 성공했을 때만 교체
  del store
  swap_in_new_db()
  log("저장 완료")

if __name__ == "__main__":
  main()
