import json
from fastapi.responses import StreamingResponse
from rag import answer, stream_answer
from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="FC Tactics AI")

app.add_middleware(
  CORSMiddleware,
  allow_origins=[
    "http://localhost:5173",          # Vite 개발 서버
    "http://localhost:3000",          # CRA 개발 서버
    "https://fctactics.vercel.app",   # 배포된 사이트
  ],
  allow_methods=["*"],
  allow_headers=["*"],
)

# 요청/응답 형식 정의
class ChatRequest(BaseModel):
  question: str

class Source(BaseModel):
  source: str
  page: int
  source: float

class ChatResponse(BaseModel):
  answer: str
  sources: list[Source]

@app.get("/health")
def health():
  return {"status": "ok"}

@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
  text, sources = answer(req.question)
  return ChatResponse(answer=text, sources=sources)

@app.post("/chat/stream")
def chat_stream(req: ChatRequest):
  def event_generator():
    for event in stream_answer(req.question):
      yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
    yield "data: [DONE]\n\n"

  return StreamingResponse(event_generator(), media_type="text/event-stream")