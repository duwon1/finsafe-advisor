"""배포한 사이트에서 "시연"을 누른 브라우저의 요청을 노트북의 시연 서버(app/demo.py)로 넘긴다. 나머지는 원래 사이트가 답한다.

노트북 앞의 문지기(app/gate.py)는 모델로 가는 길과 같고 열쇠도 같다. 화면의 파일(/static)은 원래 사이트가 준다.
"""
from collections.abc import Callable
from http.cookies import SimpleCookie

import httpx
from fastapi import Request, Response
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

from app.desk import CHAT
from app.door import COOKIE, VISITOR

DEMO = "finsafe_demo"   # 시연에 들어와 있는 브라우저
CLOSED = "지금은 시연이 열려 있지 않습니다."
PAGE = ('<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>시연 | 핀세이프</title>'
        f'<body style="background:#000;color:#fff;font-family:sans-serif;text-align:center;padding-top:30vh"><p>{CLOSED}</p>'
        '<p><a href="/login" style="color:#d9b36c">로그인해서 이용하기</a></p></body></html>')
KEPT = ("content-type", "location", "cache-control", "set-cookie")   # 브라우저에 돌려줄 머리글
TIMEOUT = 200   # 초


class Relay:
    def __init__(self, app, base: str, key: str, client: Callable[[], httpx.AsyncClient] = lambda: httpx.AsyncClient(timeout=TIMEOUT)):
        self.app, self.base, self.key, self.client = app, base.rstrip("/"), key, client

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] == "http" and not scope["path"].startswith("/static/"):
            request = Request(scope, receive)
            if scope["path"] == "/demo" or DEMO in request.cookies:
                response = await self._ask(request)
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)

    async def _ask(self, request: Request) -> Response:
        mine = SimpleCookie({name: request.cookies[name] for name in (COOKIE, VISITOR, CHAT) if name in request.cookies})   # 구글로 로그인한 열쇠는 넘기지 않는다
        headers = {"Authorization": f"Bearer {self.key}", "Accept-Encoding": "identity", "Cookie": "; ".join(f"{m.key}={m.coded_value}" for m in mine.values()),
                   "Content-Type": request.headers.get("content-type", "application/json")}
        path, http = request.url.path, self.client()   # 버셀은 요청마다 다른 곳에서 돌 수 있어 연결을 남겨 두지 않는다
        try:
            got = await http.send(http.build_request(request.method, f"{self.base}/site{path}", content=await request.body(), headers=headers, params=request.query_params), stream=True)
        except httpx.HTTPError:
            await http.aclose()
            return self._closed(path)
        if "x-finsafe" not in got.headers:   # 시연 서버까지 닿지 못하고 문지기나 터널이 답했다
            await got.aclose()
            await http.aclose()
            return self._closed(path)

        async def body():
            try:
                async for piece in got.aiter_raw():
                    yield piece
            finally:
                await got.aclose()
                await http.aclose()
        response = StreamingResponse(body(), got.status_code)
        response.raw_headers = [(name.encode(), value.encode("latin-1")) for name, value in got.headers.multi_items() if name in KEPT]
        if path == "/demo":
            response.set_cookie(DEMO, "1", httponly=True, samesite="lax", secure=True)
        elif path == "/api/logout":
            self._let_go(response)
        return response

    def _closed(self, path: str) -> Response:
        response = JSONResponse({"detail": CLOSED}, 503) if path.startswith("/api/") else HTMLResponse(PAGE, 503)
        self._let_go(response)
        return response

    @staticmethod
    def _let_go(response: Response) -> None:
        """원래 사이트로 돌려보낸다. 상담 번호를 두면 원래 사이트가 그 상담을 찾는다."""
        for name in (DEMO, CHAT):
            response.delete_cookie(name)
