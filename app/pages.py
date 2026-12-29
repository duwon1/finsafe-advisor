"""화면의 주소. 화면은 web/에서 React로 쓰고 빌드해 app/static에 둔 것이다. 누구에게 어느 화면을 줄지는 여기서 정한다."""
import mimetypes
from contextlib import suppress
from pathlib import Path

from fastapi import APIRouter, FastAPI, Request
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from app.catalog import FICTIONAL_NOTE
from app.desk import CHAT, Desk
from app.supabase import Unreachable

STATIC = Path(__file__).resolve().parent / "static"
mimetypes.add_type("font/woff2", ".woff2")   # 윈도우의 파이썬은 모르는 형식이라, 알려 주지 않으면 이미 압축된 글꼴을 또 압축한다
SIGN_IN, SIGN_OUT = '<a class="line" href="/login">로그인</a>', '<button class="line" id="signout" type="button">로그아웃</button>'   # 메인 화면 오른쪽 위. 누르면 하는 일은 web/src/entries/main.js
FRESH = {"Cache-Control": "no-store"}   # 담아 두면 로그아웃한 뒤에도 뒤로 가기로 대화가 보인다


class Built(StaticFiles):
    """빌드한 파일. assets의 이름에는 내용의 해시가 붙어 있어 같은 이름이면 늘 같은 내용이다. 한 번 받으면 1년 동안 다시 묻지 않게 한다."""

    def file_response(self, full_path, *args, **kwargs):
        response = super().file_response(full_path, *args, **kwargs)
        response.headers["Cache-Control"] = "public, max-age=31536000, immutable" if Path(full_path).parent.name == "assets" else "no-cache"
        return response


def serve(app: FastAPI) -> None:
    """빌드한 파일만 압축해서 보낸다. 서버 전체에 걸면 한 줄씩 나가야 하는 상담의 답까지 압축하려고 모은다. 글꼴은 이미 압축돼 있어 저절로 빠진다."""
    app.mount("/static", GZipMiddleware(Built(directory=STATIC), minimum_size=1000), name="static")


def _page(name: str) -> FileResponse:
    return FileResponse(STATIC / f"{name}.html", headers=FRESH)


def routes(desk: Desk) -> APIRouter:
    router = APIRouter()

    def inside(request: Request) -> bool:
        """들어와 있는지. Supabase에 닿지 않아 모르면 화면은 열어 주고, 그 안에서 까닭을 말한다."""
        try:
            return desk.door.who(request) is not None
        except Unreachable:
            return True

    def to(request: Request, path: str) -> RedirectResponse:
        """발표용 주소(?demo)를 다음 화면까지 가져간다(web/src/parts/server.js의 keep과 같다)."""
        return RedirectResponse(path + ("?demo" if "demo" in request.query_params else ""), 303)

    def noted(name: str) -> str:
        """푸터의 상품 출처를 지금 쓰는 상품에 맞춘 화면."""
        return (STATIC / f"{name}.html").read_text(encoding="utf-8").replace(FICTIONAL_NOTE, desk.catalog.note)

    @router.get("/")
    def main_page(request: Request) -> HTMLResponse:
        text = noted("index")
        with suppress(Unreachable):   # Supabase에 닿지 않아 모르면 "로그인"으로 둔다. 눌러도 들어와 있으면 상담으로 간다
            if desk.door.who(request) is not None:
                text = text.replace(SIGN_IN, SIGN_OUT)
        return HTMLResponse(text, headers=FRESH)

    @router.get("/login")
    def login_page(request: Request):
        return to(request, "/chat") if inside(request) else _page("signin" if desk.door.kind == "google" else "login")

    @router.get("/profile")
    def profile_page(request: Request):
        return _page("profile") if inside(request) else to(request, "/login")

    @router.get("/survey")
    def survey_page(request: Request):
        return _page("survey") if inside(request) else to(request, "/login")

    @router.get("/chat")
    def chat_page(request: Request):
        if not inside(request):
            return to(request, "/login")
        return _page("chat") if request.cookies.get(CHAT) else to(request, "/profile")

    @router.get("/privacy")
    def privacy_page() -> HTMLResponse:
        return HTMLResponse(noted("privacy"), headers=FRESH)

    @router.get("/notice")
    def notice_page() -> HTMLResponse:
        return HTMLResponse(noted("notice"), headers=FRESH)

    @router.get("/funds")
    def funds_page() -> FileResponse:
        return _page("funds")

    @router.get("/api/funds")
    def funds() -> dict:
        """AI가 쓰는 상품 가운데 펀드. 로그인하지 않아도 본다."""
        shown = desk.catalog.products if desk.catalog.listed else []
        return {"note": desk.catalog.note, "funds": [{"name": p.product_name, "company": p.company, "kind": p.product_type, "grade": p.risk_grade} for p in shown if p.category == "증권"]}

    if desk.door.kind == "google":
        @router.get("/auth/callback")
        def callback_page() -> FileResponse:
            """구글은 ID 토큰을 주소의 # 뒤에 붙여 준다. 서버에는 오지 않으므로 이 화면이 꺼내서 같은 주소로 낸다(app/members.py)."""
            return _page("arrive")

    return router
