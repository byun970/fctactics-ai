import json
import httpx

with httpx.stream(
  "POST",
  "http://127.0.0.1:8000/chat/stream",
    json={"question": "상대가 롱볼로 나오면 어떻게 해?"},
    timeout=60,
) as r:
  for line in r.iter_lines():
    if not line.startswith("data: "):
      continue
    payload = line[6:]
    if payload == "[DONE]" :
      break
    event = json.loads(payload)
    if event["type"] == "sources":
      print("출처:", event["data"], "\n")
    else:
      print(event["data"], end="", flush=True)
print()