"""고객 화면 서버: python -m app.web

로그인한 사람마다 대화 하나를 메모리에 들고 있다. 대화 규칙은 app/chat.py에, 화면은 app/static에 있다.
"""
import json
import os
import queue
import secrets
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StringConstraints

from agents.llm import LLM, OllamaLLM
from app.accounts import demo_accounts, sign_in
from app.catalog import FICTIONAL_NOTE, Catalog, open_catalog
from app.chat import Chat, load_talks
from app.decision_log import LogEntry
from app.steps import step_view
from core.fixtures import get_customer
from core.models import Customer, Product
from rules.diagnosis import diagnosis_state
from rules.suitability import allowed_range
from search.embedder import SearchError

COOKIE = "finsafe_session"
VISITOR = "finsafe_visitor"   # 브라우저마다 다른 표. 계정을 여럿이 함께 쓰므로 지난 상담은 이것까지 같아야 보인다
VISITOR_DAYS = 30
STATIC = Path(__file__).resolve().parent / "static"
FONTS = STATIC.parent.parent / "docs" / "assets" / "fonts"
MODEL_TIMEOUT = 180   # 초. 연결이 끊긴 채 답을 끝없이 기다리지 않게 한다

WRONG = "아이디나 비밀번호가 맞지 않아요."
CHANGED = "바뀐 내용으로 투자성향을 다시 진단받아 주세요. 그 뒤에 상담할 수 있어요."
NO_DIAGNOSIS = {"없음": "투자성향 진단 결과가 없어요. 먼저 진단을 받아 주세요. 결과가 있어야 맞는 상품을 권해 드릴 수 있어요.",
                "기한 지남": "진단받은 지 1년이 넘었어요. 투자성향을 다시 진단받아 주세요."}
BUSY = "아직 답을 만들고 있어요."
SERVER_DOWN = "지금은 상담할 수 없어요. 잠시 뒤에 다시 시도해 주세요."

Models = tuple[LLM, LLM, LLM, LLM]   # 말과 조건을 읽는 모델, 상품을 고르는 모델, 주의할 점과 꼭 원하는 것을 보는 모델, 설명하는 모델
Words = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]


class Login(BaseModel):
    login_id: str = Field(max_length=100)
    password: str = Field(max_length=200)


class Profile(BaseModel):
    unchanged: bool


class Said(BaseModel):
    text: Words


class Choice(BaseModel):
    product_id: str


class NewProduct(BaseModel):
    name: Words
    category: Literal["예금", "증권", "보험"]
    kind: Words
    grade: int | None = Field(default=None, ge=1, le=6)
    protected: bool
    description: Words


@dataclass
class Session:
    customer: Customer
    catalog: Catalog
    visitor: str
    chat: Chat | None = None
    steps: dict[int, list[dict]] = field(default_factory=dict)   # 몇 번째 말의 검사 과정인지
    busy: threading.Lock = field(default_factory=threading.Lock)

    def open(self, models: Models) -> None:
        shelf = self.catalog
        self.chat, self.steps = Chat(self.customer, shelf.products, *models, retriever=shelf.retriever, visitor=self.visitor), {}

    @contextmanager
    def alone(self) -> Iterator[None]:
        """답을 만드는 동안에는 대화를 건드리지 못하게 한다."""
        if not self.busy.acquire(blocking=False):
            raise HTTPException(409, BUSY)
        try:
            yield
        finally:
            self.busy.release()

    def view(self, start: int = 0) -> dict:
        """start번째 말부터 화면에 보낼 것."""
        messages = [{**m.model_dump(), "steps": self.steps.get(n, [])} for n, m in enumerate(self.chat.messages)][start:]
        return {"messages": messages, "suggestions": self.chat.suggestions(), "choosable": [card.product_id for card in self.chat.shown]}


def _models() -> Models:
    """따로 정하지 않으면 넷이 같은 모델이다."""
    import ollama
    client = ollama.Client(timeout=MODEL_TIMEOUT)
    return tuple(OllamaLLM(model=os.environ.get(name), client=client) for name in ("OLLAMA_MODEL", "RECOMMEND_MODEL", "JUDGE_MODEL", "EXPLAIN_MODEL"))


def create_app(make_models: Callable[[], Models] = _models, catalog: Catalog | None = None) -> FastAPI:
    catalog = catalog or open_catalog()
    app = FastAPI(title="FinSafe Advisor", docs_url=None, redoc_url=None, openapi_url=None)
    sessions: dict[str, Session] = {}
    app.state.sessions = sessions
    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    app.mount("/fonts", StaticFiles(directory=FONTS), name="fonts")

    def current(request: Request) -> Session | None:
        return sessions.get(request.cookies.get(COOKIE, ""))

    def signed(request: Request) -> Session:
        session = current(request)
        if session is None:
            raise HTTPException(401)
        return session

    def talking(session: Annotated[Session, Depends(signed)]) -> Session:
        if session.chat is None:
            raise HTTPException(403)
        return session

    Signed, Talking = Annotated[Session, Depends(signed)], Annotated[Session, Depends(talking)]

    # ---- 화면 ----

    def page(name: str) -> FileResponse:
        """브라우저가 화면을 담아 두지 않게 한다. 담아 두면 로그아웃한 뒤에도 뒤로 가기로 대화가 보인다."""
        return FileResponse(STATIC / f"{name}.html", headers={"Cache-Control": "no-store"})

    @app.get("/")
    def main_page() -> HTMLResponse:
        text = (STATIC / "index.html").read_text(encoding="utf-8")
        return HTMLResponse(text.replace(FICTIONAL_NOTE, catalog.note), headers={"Cache-Control": "no-store"})

    @app.get("/login")
    def login_page(request: Request):
        return RedirectResponse("/chat", 303) if current(request) else page("login")

    @app.get("/profile")
    def profile_page(request: Request):
        return page("profile") if current(request) else RedirectResponse("/login", 303)

    @app.get("/chat")
    def chat_page(request: Request):
        session = current(request)
        if session is None or session.chat is None:
            return RedirectResponse("/profile" if session else "/login", 303)
        return page("chat")

    # ---- 로그인과 투자성향 ----

    @app.get("/api/demo")
    def demo() -> list[dict]:
        return demo_accounts()

    @app.post("/api/login")
    def login(body: Login, request: Request, response: Response) -> dict:
        customer_id = sign_in(body.login_id, body.password)
        if customer_id is None:
            raise HTTPException(401, WRONG)
        sessions.pop(request.cookies.get(COOKIE, ""), None)
        token = secrets.token_urlsafe(32)
        visitor = request.cookies.get(VISITOR) or secrets.token_urlsafe(32)
        sessions[token] = Session(get_customer(customer_id), catalog, visitor)
        response.set_cookie(COOKIE, token, httponly=True, samesite="lax")
        response.set_cookie(VISITOR, visitor, max_age=VISITOR_DAYS * 24 * 60 * 60, httponly=True, samesite="lax")
        return {"ok": True}

    @app.post("/api/logout")
    def logout(request: Request, response: Response) -> dict:
        sessions.pop(request.cookies.get(COOKIE, ""), None)
        response.delete_cookie(COOKIE)
        return {"ok": True}

    @app.get("/api/me")
    def me(session: Signed) -> dict:
        c = session.customer
        state = diagnosis_state(c, date.today())
        return {"label": c.label, "about": f"{c.age} {c.job}", "risk_type": c.risk_type, "diagnosed_on": c.diagnosed_on, "state": state,
                "grades": allowed_range(c.risk_type) if c.risk_type else None, "guide": NO_DIAGNOSIS.get(state)}

    @app.post("/api/profile")
    def profile(body: Profile, session: Signed) -> dict:
        state = diagnosis_state(session.customer, date.today())
        with session.alone():
            if state != "있음" or not body.unchanged:
                session.chat = None
                return {"ok": False, "text": NO_DIAGNOSIS.get(state, CHANGED)}
            if session.chat is None:
                session.open(make_models())
        return {"ok": True}

    # ---- 대화 ----

    @app.get("/api/chat")
    def chat(session: Talking) -> dict:
        return {**session.view(), "busy": session.busy.locked()}

    @app.post("/api/chat/new")
    def new_chat(session: Talking) -> dict:
        with session.alone():
            session.open(make_models())
            return session.view()

    @app.post("/api/chat/say")
    def say(body: Said, session: Talking) -> StreamingResponse:
        """한 줄에 JSON 하나씩 보낸다. 단계가 끝날 때마다 step, 마지막에 done이나 error."""
        if not session.busy.acquire(blocking=False):
            raise HTTPException(409, BUSY)
        chat, events = session.chat, queue.Queue()
        names, seen = {p.product_id: p.product_name for p in chat.products}, []

        def on_step(entry: LogEntry) -> None:
            seen.append(step_view(entry, names))
            events.put({"type": "step", **seen[-1]})

        def work() -> None:
            last = {"type": "error", "text": SERVER_DOWN}
            try:
                new = chat.say(body.text, on_step)
                session.steps[len(chat.messages) - len(new)] = seen
                last = {"type": "done", **session.view(len(chat.messages) - len(new))}
            except Exception as error:   # 모델 서버가 꺼져 있어도 화면은 살아 있어야 한다
                print(f"상담 오류: {type(error).__name__}: {error!a}")
            finally:
                session.busy.release()
                events.put(last)

        def lines() -> Iterator[str]:
            while True:
                event = events.get()
                yield json.dumps(event, ensure_ascii=False) + "\n"
                if event["type"] != "step":
                    return

        threading.Thread(target=work, daemon=True).start()
        return StreamingResponse(lines(), media_type="application/x-ndjson")

    @app.post("/api/chat/choose")
    def choose(body: Choice, session: Talking) -> dict:
        with session.alone():
            try:
                new = session.chat.choose(body.product_id)
            except ValueError as error:
                raise HTTPException(409, str(error)) from None
            except Exception as error:   # 이해 확인 질문을 만들 모델이 꺼져 있다. 대화는 누르기 전으로 돌아가 있다
                print(f"상담 오류: {type(error).__name__}: {error!a}")
                raise HTTPException(503, SERVER_DOWN) from None
            return session.view(len(session.chat.messages) - len(new))

    @app.post("/api/chat/product")
    def add_product(body: NewProduct, session: Talking) -> dict:
        """발표용. 새로 나온 상품을 이 대화의 목록에만 넣는다."""
        with session.alone():
            number = sum(p.product_id.startswith("NEW-") for p in session.chat.products) + 1
            try:
                session.chat.add_product(Product(
                    product_id=f"NEW-{number}", category=body.category, product_type=body.kind, product_name=body.name, company="",
                    risk_grade=body.grade, principal_protected=body.protected, description=body.description))
            except SearchError:
                raise HTTPException(503, SERVER_DOWN) from None
        return {"name": body.name}

    @app.get("/api/talks")
    def talks(session: Talking) -> list[dict]:
        return [{"chat_id": t.chat_id, "created_at": t.created_at, "title": next(m.text for m in t.messages if m.role == "고객")}
                for t in load_talks(session.customer.customer_id, session.visitor) if t.chat_id != session.chat.chat_id]

    @app.get("/api/talks/{chat_id}")
    def talk(chat_id: str, session: Talking) -> dict:
        found = next((t for t in load_talks(session.customer.customer_id, session.visitor) if t.chat_id == chat_id), None)
        if found is None:
            raise HTTPException(404)
        return {"created_at": found.created_at, "messages": [m.model_dump() for m in found.messages]}

    return app


def main() -> None:
    import uvicorn
    if os.environ.get("PRODUCT_INDEX_PATH"):   # 가상 상품으로 켠 공개용 화면의 지난 상담에 실제 상품 이름이 나오지 않게 따로 둔다
        os.environ.setdefault("DECISION_LOG_DIR", "logs/real")
    uvicorn.run(create_app(), host="127.0.0.1", port=int(os.environ.get("UI_PORT", "7860")), log_level="warning")


if __name__ == "__main__":
    main()
