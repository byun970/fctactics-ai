import time
from collections import defaultdict, deque
from fastapi import HTTPException, Request

# 무료 Gemini 한도를 한 명이 다 쓰지 못하게 막는다.
# 서버 프로세스가 1개(WEB_CONCURRENCY=1)라 메모리 카운터로 충분하다. 재시작하면 초기화된다.
PER_IP_LIMIT = 10      # IP 하나가 1분에 보낼 수 있는 질문 수
GLOBAL_LIMIT = 60      # 모든 사용자를 합쳐 1분에 처리할 질문 수
WINDOW_SECONDS = 60

_per_ip: dict[str, deque] = defaultdict(deque)
_global: deque = deque()

def _client_ip(request: Request) -> str:
  # Render 같은 프록시 뒤에서는 실제 IP가 X-Forwarded-For 첫 값에 담긴다.
  # 이 헤더는 조작될 수 있어서, 전체 한도(GLOBAL_LIMIT)를 함께 둔다.
  forwarded = request.headers.get("x-forwarded-for")
  if forwarded:
    return forwarded.split(",")[0].strip()
  return request.client.host if request.client else "unknown"

def _drop_old(bucket: deque, now: float):
  while bucket and now - bucket[0] > WINDOW_SECONDS:
    bucket.popleft()

def rate_limit(request: Request):
  """FastAPI 의존성: 한도를 넘으면 429."""
  now = time.monotonic()
  ip = _client_ip(request)
  bucket = _per_ip[ip]

  _drop_old(bucket, now)
  _drop_old(_global, now)

  if len(bucket) >= PER_IP_LIMIT or len(_global) >= GLOBAL_LIMIT:
    retry_after = int(WINDOW_SECONDS - (now - (bucket[0] if bucket else _global[0]))) + 1
    raise HTTPException(
      status_code=429,
      detail="요청이 너무 많아요. 잠시 후 다시 시도해 주세요.",
      headers={"Retry-After": str(max(retry_after, 1))},
    )

  bucket.append(now)
  _global.append(now)

  # 오래 안 온 IP가 쌓여 메모리가 커지지 않게 가끔 정리
  if len(_per_ip) > 5000:
    for key in [k for k, v in _per_ip.items() if not v]:
      del _per_ip[key]
