import json
from typing import Any, Literal
from fastapi import Depends
from fastapi.responses import StreamingResponse
from rag import answer, stream_answer
from ratelimit import rate_limit
from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator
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
# 입력 크기 제한 (무료 LLM 한도·비용 보호). rag.py는 어차피 최근 6개만 쓴다.
MAX_QUESTION_CHARS = 1000
MAX_HISTORY_MESSAGES = 20   # 프론트가 전체 대화를 보내도 최근 것만 남긴다
MAX_MESSAGE_CHARS = 2000    # 긴 답변은 잘라서 받는다 (거부하면 대화가 끊긴다)
MAX_STATS_JSON_CHARS = 8000

class Message(BaseModel):
  role: Literal["user", "assistant"]
  content: str

  @field_validator("content")
  @classmethod
  def clip_content(cls, v: str) -> str:
    return v[:MAX_MESSAGE_CHARS]

class ChatRequest(BaseModel):
  question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
  history: list[Message] = []  # 이전 대화 (없으면 단발 질문)
  stats: dict[str, Any] | None = None  # 프론트가 보내는 구단주 전적 (자유 형식 JSON)

  @field_validator("history")
  @classmethod
  def keep_recent(cls, v: list[Message]) -> list[Message]:
    return v[-MAX_HISTORY_MESSAGES:]

  @field_validator("stats")
  @classmethod
  def limit_stats(cls, v: dict[str, Any] | None) -> dict[str, Any] | None:
    if v is not None and len(json.dumps(v, ensure_ascii=False)) > MAX_STATS_JSON_CHARS:
      raise ValueError(f"stats는 JSON {MAX_STATS_JSON_CHARS}자 이하여야 합니다")
    return v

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

@app.post("/chat", response_model=ChatResponse, dependencies=[Depends(rate_limit)])
def chat(req: ChatRequest):
  text, sources = answer(req.question, history=[m.model_dump() for m in req.history], stats=req.stats)
  return ChatResponse(answer=text, sources=sources)

@app.post("/chat/stream", dependencies=[Depends(rate_limit)])
def chat_stream(req: ChatRequest):
  def event_generator():
    for event in stream_answer(req.question, history=[m.model_dump() for m in req.history], stats=req.stats):
      yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
    yield "data: [DONE]\n\n"

  return StreamingResponse(event_generator(), media_type="text/event-stream")