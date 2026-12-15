import json
from typing import Any, Literal
from fastapi.responses import StreamingResponse
from rag import answer, stream_answer
from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="FC Tactics AI")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "https://fctactics.vercel.app",
    ],
    allow_origin_regex=r"https://fctactics-.*\.vercel\.app",
    allow_methods=["*"],
    allow_headers=["*"],
)

# 요청/응답 형식 정의
class Message(BaseModel):
  role: Literal["user", "assistant"]
  content: str

class ChatRequest(BaseModel):
  question: str
  history: list[Message] = []  # 이전 대화 (없으면 단발 질문)
  stats: dict[str, Any] | None = None  # 프론트가 보내는 구단주 전적 (자유 형식 JSON)

class Source(BaseModel):
    source: str      
    page: int
    score: float

class ChatResponse(BaseModel):
  answer: str
  sources: list[Source]

@app.get("/health")
def health():
  return {"status": "ok"}

@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
  text, sources = answer(req.question, history=[m.model_dump() for m in req.history], stats=req.stats)
  return ChatResponse(answer=text, sources=sources)

@app.post("/chat/stream")
def chat_stream(req: ChatRequest):
  def event_generator():
    for event in stream_answer(req.question, history=[m.model_dump() for m in req.history], stats=req.stats):
      yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
    yield "data: [DONE]\n\n"

  return StreamingResponse(event_generator(), media_type="text/event-stream")