"""고객 화면 서버: python -m app.web

화면의 주소는 app/pages.py에, 회원은 app/members.py에, 상담은 app/talking.py에 있고, 셋 다 app/desk.py에서 지금 온 사람과 상담을 받는다.
요청마다 상담을 꺼내 이어 가고 다시 넣는다. 요청 사이에 기억하는 것이 없다.
"""
import os
from collections.abc import Callable

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse

from agents.llm import OllamaLLM
from agents.web import Keenable, Search
from app import members, pages, talking
from app.catalog import Catalog, open_catalog
from app.desk import Desk, Models
from app.door import Door, open_door
from app.settings import load_env
from app.supabase import SignedOut, Unreachable

MODEL_TIMEOUT = 180   # 초. 연결이 끊긴 채 답을 끝없이 기다리지 않게 한다
NO_PAGE = '<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>없는 페이지 | 핀세이프</title><body style="background:#000;color:#fff;font-family:sans-serif;text-align:center;padding-top:30vh"><p>찾으시는 페이지가 없습니다.</p><p><a href="/" style="color:#d9b36c">처음으로</a></p></body></html>'
MEMBERS_DOWN = "지금은 회원 정보를 불러올 수 없습니다. 잠시 후 다시 시도해 주세요."


def _models() -> Models:
    """따로 정하지 않으면 넷이 같은 모델이다."""
    import ollama
    client = ollama.Client(timeout=MODEL_TIMEOUT)
    return tuple(OllamaLLM(model=os.environ.get(name), client=client) for name in ("OLLAMA_MODEL", "RECOMMEND_MODEL", "JUDGE_MODEL", "EXPLAIN_MODEL"))


def create_app(make_models: Callable[[], Models] = _models, catalog: Catalog | None = None, door: Door | None = None,
               practice: bool = True, search: Search | None = None) -> FastAPI:
    """practice: 발표할 때 새 상품을 넣는 주소를 연다. search: 한도와 세율을 찾는 검색."""
    desk = Desk(door or open_door(), catalog or open_catalog(), make_models, search)
    app = FastAPI(title="FinSafe Advisor", docs_url=None, redoc_url=None, openapi_url=None)
    pages.serve(app)
    for part in (pages, members, talking):
        app.include_router(part.routes(desk))
    if practice:
        app.include_router(talking.practice_routes(desk))

    @app.exception_handler(SignedOut)
    def signed_out(*_) -> JSONResponse:
        return JSONResponse({"detail": None}, 401)

    @app.exception_handler(Unreachable)
    def members_down(_, error: Unreachable) -> JSONResponse:
        print(f"회원 정보 오류: {error!a}")
        return JSONResponse({"detail": MEMBERS_DOWN}, 503)

    @app.exception_handler(404)
    def no_page(request: Request, error) -> JSONResponse | HTMLResponse:
        """주소를 잘못 친 고객에게 {"detail":"Not Found"}가 그대로 보이지 않게 한다."""
        if request.url.path.startswith(("/api/", "/static/")):
            return JSONResponse({"detail": error.detail}, 404)
        return HTMLResponse(NO_PAGE, 404)

    @app.middleware("http")
    async def finish(request: Request, call_next):
        response = await call_next(request)
        if request.url.path.startswith("/api/"):   # 담아 두면 뒤로 갔을 때 옛 대화와 바꾸기 전 투자성향이 나온다
            response.headers.update(pages.FRESH)
        if desk.door.kind == "google":
            desk.door.hand_over(request, response)
        return response

    return app


def main() -> None:
    import uvicorn
    load_env()
    if os.environ.get("PRODUCT_FILE"):   # 상품 목록마다 지난 상담을 따로 둔다. 다른 목록의 상품이 섞여 나오지 않는다
        os.environ.setdefault("DECISION_LOG_DIR", "logs/disclosed")
    elif os.environ.get("PRODUCT_INDEX_PATH"):   # 가상 상품으로 켠 공개용 화면의 지난 상담에 실제 상품 이름이 나오지 않게 따로 둔다
        os.environ.setdefault("DECISION_LOG_DIR", "logs/real")
    uvicorn.run(create_app(search=Keenable(os.environ.get("KEENABLE_API_KEY"))), host="127.0.0.1", port=int(os.environ.get("UI_PORT", "7860")), log_level="warning")


if __name__ == "__main__":
    main()
