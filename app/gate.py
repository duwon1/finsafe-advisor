"""모델 앞의 문지기: python -m app.gate

인터넷에 올린 사이트는 이 문지기를 거쳐서만 모델에 닿는다. 열쇠(GATE_KEY)가 맞는 요청만, 그 가운데 답 만들기(/api/chat)만 모델에 넘긴다.
모델 서버(Ollama)에는 열쇠를 확인하는 기능이 없고, 모델을 받거나 지우는 주소까지 함께 열려 있어서 그대로 인터넷에 열면 안 된다.
"""
import hmac
import os
from contextlib import suppress

import httpx
from fastapi import FastAPI, HTTPException, Request, Response

from app.settings import load_env

TIMEOUT = 200   # 초. 상담 서버가 기다리는 180초보다 길게 둔다
SHORTEST = 32   # 글자


def create_gate(key: str, upstream: str, http: httpx.AsyncClient | None = None) -> FastAPI:
    app, http = FastAPI(docs_url=None, redoc_url=None, openapi_url=None), http or httpx.AsyncClient(timeout=TIMEOUT)
    expected = f"Bearer {key}".encode()

    @app.post("/api/chat")
    async def chat(request: Request) -> Response:
        if not hmac.compare_digest(request.headers.get("authorization", "").encode("latin-1"), expected):   # 본문을 읽기 전에 본다
            raise HTTPException(401)
        with suppress(httpx.HTTPError):
            answer = await http.post(f"{upstream}/api/chat", content=await request.body(), headers={"Content-Type": "application/json"})
            return Response(answer.content, answer.status_code, media_type="application/json")
        raise HTTPException(502)

    return app


def main() -> None:
    import uvicorn
    load_env()
    key = os.environ.get("GATE_KEY", "")
    if len(key) < SHORTEST:
        raise SystemExit(f"GATE_KEY를 {SHORTEST}글자 이상으로 적어 주세요. 열쇠 없이 모델을 열지 않아요.")
    uvicorn.run(create_gate(key, os.environ.get("GATE_UPSTREAM") or "http://127.0.0.1:11434"), host="127.0.0.1", port=int(os.environ.get("GATE_PORT") or 7950), log_level="warning")


if __name__ == "__main__":
    main()
