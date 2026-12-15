# ⚽ FC TACTICS AI

> [FC TACTICS](https://github.com/byun970/fctactics)의 **AI 코치 챗봇** 백엔드. 팀 전술 문서를 근거로 질문에 답하는 RAG API

**🔗 사용해 보기: https://fctactics.vercel.app** (오른쪽 아래 AI 코치 버튼)

<br />

## 주요 기능

| 기능 | 설명 |
|---|---|
| 문서 기반 답변 | 전술 PDF에서 질문과 가까운 내용을 찾아 그 내용만으로 답한다. 문서에 없으면 "모르겠습니다"라고 답한다 |
| 출처 표시 | 답변에 참고한 문서 번호를 [1]처럼 달고, 파일명·페이지·유사도 점수를 함께 돌려준다 |
| 스트리밍 응답 | SSE로 출처를 먼저 보내고 답변은 토큰 단위로 흘려보내 화면에 바로 타이핑되듯 나온다 |

<br />

## 기술 스택

| 구분 | 사용 기술 |
|---|---|
| API 서버 | FastAPI, Uvicorn |
| RAG | LangChain, Chroma (벡터 DB) |
| LLM / 임베딩 | Google Gemini (`gemini-3.5-flash-lite`, `gemini-embedding-001`) |
| 문서 처리 | pypdf |
| 배포 | Render |

<br />

## 구조

```
[인덱싱 — ingest.py, 한 번 실행]
data/*.pdf ─▶ 페이지별 텍스트 추출 ─▶ 청킹(200자, 30자 겹침) ─▶ Gemini 임베딩 ─▶ chroma_db/

[질문 — POST /chat/stream]
질문 ─▶ Chroma 유사도 검색(상위 3개) ─▶ 프롬프트에 문서 삽입 ─▶ Gemini 스트리밍
                                                          │
브라우저 ◀── data: {"type":"sources"} ─ data: {"type":"token"} ... ─ data: [DONE]
```

```
fctactics-ai/
├── main.py      # FastAPI 앱, CORS, 엔드포인트
├── rag.py       # 검색 + 프롬프트 + LLM 호출 (일반 / 스트리밍)
├── ingest.py    # PDF → 청크 → 임베딩 → Chroma 저장
├── data/        # 전술 문서
└── study/       # 만들면서 단계별로 연습한 스크립트
```

<br />

## API

| 메서드 | 경로 | 설명 |
|---|---|---|
| GET | `/health` | 서버 상태 확인 |
| POST | `/chat` | `{ "question": "..." }` → `{ answer, sources[] }` 한 번에 응답 |
| POST | `/chat/stream` | 같은 요청을 SSE로 스트리밍 (`sources` → `token`… → `[DONE]`) |

요청의 선택 필드:
- `history`: `[{ "role": "user" | "assistant", "content": "..." }]` — 이전 대화(최근 6개 반영)
- `stats`: 구단주 전적 JSON(형식 자유, 4000자까지 반영) — 있으면 전적을 근거로 피드백하고, 맞는 전술은 문서에서 찾아 연결한다

입력 제한 (무료 LLM 한도 보호):

| 항목 | 제한 | 초과 시 |
|---|---|---|
| `question` | 1~1000자 | 422 |
| `history` | 최근 20개만 사용, 메시지당 2000자로 자름 | 잘라서 처리 |
| `stats` | JSON 8000자 | 422 |
| 요청 횟수 | IP당 1분 10회, 전체 1분 60회 | 429 + `Retry-After` |

```bash
curl -N -X POST http://localhost:8000/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"question": "하이프레스는 언제 시작해?"}'
```

<br />

## 실행 방법

```bash
git clone https://github.com/byun970/fctactics-ai.git
cd fctactics-ai
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env      # GEMINI_API_KEY 입력
python ingest.py          # chroma_db/ 생성 (문서를 바꾸면 다시 실행)
uvicorn main:app --reload
```

- Gemini API 키는 [Google AI Studio](https://aistudio.google.com)에서 발급받는다.
- `chroma_db/`는 git에 올리지 않으므로 배포 서버에서도 빌드할 때 `ingest.py`를 실행해야 한다.
- Render 설정: **Build Command** `pip install -r requirements.txt && python ingest.py`, **Start Command** `uvicorn main:app --host 0.0.0.0 --port $PORT`. 임베딩을 빌드에서 한 번만 하므로 서버가 잠들었다 깰 때마다 다시 만들지 않는다. 임베딩이 실패하면 빌드가 실패해 이전 버전이 계속 서비스된다.
- `ingest.py`는 새 DB를 `chroma_db_new/`에 만들고 성공했을 때만 `chroma_db/`와 교체한다(실패하면 기존 DB 유지).
- 프론트는 [fctactics](https://github.com/byun970/fctactics)의 `VITE_AI_API_URL`에 이 서버 주소를 넣는다.

<br />

## 개선 예정
- [x] 대화 맥락 유지 (요청에 `history`를 담아 보내면 최근 6개 메시지를 반영, 후속 질문은 독립 질문으로 재작성해 검색)
- [x] 구단주 전적 데이터와 연결해 개인 맞춤 전술 조언 (프론트가 요청에 `stats`를 담아 보내면 전적 기반 피드백)
- [ ] 검색 품질 평가 (질문-정답 세트로 정확도 측정)
- [ ] Render 무료 플랜 콜드 스타트 대응 (프론트는 서버 깨우기 완료. 임베딩을 빌드 단계로 옮기는 Render 설정 변경 필요)
