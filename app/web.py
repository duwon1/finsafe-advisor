"""고객 화면 서버: python -m app.web

요청마다 상담을 꺼내 이어 가고 다시 넣는다. 요청 사이에 기억하는 것이 없다. 대화 규칙은 app/chat.py에, 로그인은 app/door.py에,
상담을 두는 곳은 app/talks.py에, 화면은 app/static에 있다.
"""
import json
import os
import queue
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StringConstraints

from agents.llm import LLM, OllamaLLM
from app.accounts import demo_accounts
from app.catalog import FICTIONAL_NOTE, Catalog, open_catalog
from app.chat import Chat, TalkState
from app.decision_log import LogEntry
from app.door import NONCE, Door, Person, open_door, today
from app.settings import load_env
from app.steps import step_view
from app.supabase import SignedOut, Unreachable
from app.talks import Head, Kept, Turn, Unreadable
from core.models import Customer, Product, RiskType
from rules.diagnosis import diagnosis_state
from rules.suitability import allowed_range
from rules.survey import ABOUT, QUESTIONS, SurveyError, judge
from search.embedder import SearchError

CHAT = "finsafe_chat"   # 지금 하는 상담의 번호
STATIC = Path(__file__).resolve().parent / "static"
FONTS = STATIC.parent.parent / "docs" / "assets" / "fonts"
MODEL_TIMEOUT = 180   # 초. 연결이 끊긴 채 답을 끝없이 기다리지 않게 한다

WRONG = "아이디나 비밀번호가 맞지 않아요."
CHANGED = "바뀐 내용으로 투자성향을 다시 확인해 주세요."
NO_DIAGNOSIS = {"없음": "투자성향을 먼저 알려 주세요. 맞는 상품을 추천할 때 필요해요.",
                "기한 지남": "투자성향을 확인한 지 1년이 지났어요. 다시 확인해 주세요."}
BUSY = "아직 답변하고 있어요. 잠시만 기다려 주세요."
SERVER_DOWN = "지금은 상담할 수 없어요. 잠시 뒤에 다시 시도해 주세요."
MEMBERS_DOWN = "지금은 회원 정보를 불러올 수 없어요. 잠시 뒤에 다시 시도해 주세요."

Models = tuple[LLM, LLM, LLM, LLM]   # 말과 조건을 읽는 모델, 상품을 고르는 모델, 주의할 점과 꼭 원하는 것을 보는 모델, 설명하는 모델
Words = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]


class Login(BaseModel):
    login_id: str = Field(max_length=100)
    password: str = Field(max_length=200)


class Arrived(BaseModel):
    id_token: str = Field(default="", max_length=8000)
    error: str = Field(default="", max_length=200)


class Profile(BaseModel):
    unchanged: bool


class Risk(BaseModel):
    risk_type: RiskType


class Survey(BaseModel):
    answers: list[list[int]]   # 문항 차례대로, 고른 보기의 번호들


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
class Here:
    """들어온 사람과 지금 하는 상담."""
    person: Person
    kept: Kept

    def take_turn(self, pending: str | None = None) -> Turn:
        turn = self.person.talks.take_turn(self.kept.state, pending)
        if turn is None:
            raise HTTPException(409, BUSY)
        return turn


def _view(chat: Chat, start: int = 0) -> dict:
    """start번째 말부터 화면에 보낼 것."""
    messages = [{**m.model_dump(), "steps": chat.steps.get(n, [])} for n, m in enumerate(chat.messages)][start:]
    return {"messages": messages, "suggestions": chat.suggestions(), "choosable": [card.product_id for card in chat.shown]}


def _models() -> Models:
    """따로 정하지 않으면 넷이 같은 모델이다."""
    import ollama
    client = ollama.Client(timeout=MODEL_TIMEOUT)
    return tuple(OllamaLLM(model=os.environ.get(name), client=client) for name in ("OLLAMA_MODEL", "RECOMMEND_MODEL", "JUDGE_MODEL", "EXPLAIN_MODEL"))


def create_app(make_models: Callable[[], Models] = _models, catalog: Catalog | None = None, door: Door | None = None) -> FastAPI:
    catalog, door, models = catalog or open_catalog(), door or open_door(), cache(make_models)
    app = FastAPI(title="FinSafe Advisor", docs_url=None, redoc_url=None, openapi_url=None)
    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    app.mount("/fonts", StaticFiles(directory=FONTS), name="fonts")

    @app.exception_handler(SignedOut)
    def signed_out(*_) -> JSONResponse:
        return JSONResponse({"detail": None}, 401)

    @app.exception_handler(Unreachable)
    def members_down(_, error: Unreachable) -> JSONResponse:
        print(f"회원 정보 오류: {error!a}")
        return JSONResponse({"detail": MEMBERS_DOWN}, 503)

    def seat(customer: Customer, state: TalkState | None = None, reading: bool = False) -> Chat:
        """reading: 보기만 한다. 검색기를 붙이지 않아, 넣은 상품이 있어도 검색 모델을 부르지 않는다."""
        chat = Chat(customer, catalog.products, *models(), retriever=None if reading else catalog.retriever)
        if state:
            chat.resume(state)
        return chat

    @contextmanager
    def going_on(here: Here, turn: Turn) -> Iterator[Chat]:
        """상담을 이어 갈 자리를 만들고, 하는 일이 끝나면 넣는다. 잘 안되면 하기 전으로 되돌리고 차례를 돌려준다."""
        talks = here.person.talks
        try:
            chat = seat(here.person.customer, turn.state)
            yield chat
            if not talks.save(chat.state(), turn):
                raise TimeoutError("답이 너무 늦어 차례가 넘어갔다")
        except Exception:
            with suppress(Exception):   # 되돌리지도 못하면 시간이 지나 차례가 풀린다. 처음의 까닭을 알린다
                talks.save(turn.state, turn)
            raise

    def open_talk(response: Response) -> None:
        """새 상담의 번호만 준다. 고객이 말하기 전에는 아무 데도 적지 않는다."""
        response.set_cookie(CHAT, str(uuid4()), httponly=True, samesite="lax", secure=door.secure)

    def signed(request: Request) -> Person:
        person = door.who(request)
        if person is None:
            raise HTTPException(401)
        return person

    def current(request: Request, person: Person) -> Kept | None:
        """이어 갈 수 있는 지금 상담. 투자성향을 확인하지 않았거나 그 뒤에 성향이 바뀌었으면 없다."""
        chat_id = request.cookies.get(CHAT)
        if not chat_id or diagnosis_state(person.customer, today()) != "있음":
            return None
        try:
            kept = person.talks.get(chat_id)
        except Unreadable:   # 새 상담을 열게 한다
            return None
        if kept is None:   # 아직 한마디도 하지 않은 상담이다
            chat = seat(person.customer)
            chat.chat_id = chat_id
            return Kept(state=chat.state())
        return kept if kept.state.risk_type == person.customer.risk_type else None   # 예전 성향으로 권한 상품을 고르면 안 된다

    def talking(request: Request, person: Annotated[Person, Depends(signed)]) -> Here:
        kept = current(request, person)
        if kept is None:
            raise HTTPException(403)
        return Here(person, kept)

    Signed, Talking = Annotated[Person, Depends(signed)], Annotated[Here, Depends(talking)]

    # ---- 화면 ----

    def page(name: str) -> FileResponse:
        """브라우저가 화면을 담아 두지 않게 한다. 담아 두면 로그아웃한 뒤에도 뒤로 가기로 대화가 보인다."""
        return FileResponse(STATIC / f"{name}.html", headers={"Cache-Control": "no-store"})

    @app.get("/")
    def main_page() -> HTMLResponse:
        text = (STATIC / "index.html").read_text(encoding="utf-8")
        return HTMLResponse(text.replace(FICTIONAL_NOTE, catalog.note), headers={"Cache-Control": "no-store"})

    def inside(request: Request) -> bool:
        """들어와 있는지. Supabase에 닿지 않아 모르면 화면은 열어 주고, 그 안에서 까닭을 말한다."""
        try:
            return door.who(request) is not None
        except Unreachable:
            return True

    @app.get("/login")
    def login_page(request: Request):
        return RedirectResponse("/chat", 303) if inside(request) else page("signin" if door.kind == "google" else "login")

    @app.get("/profile")
    def profile_page(request: Request):
        return page("profile") if inside(request) else RedirectResponse("/login", 303)

    @app.get("/chat")
    def chat_page(request: Request):
        if not inside(request):
            return RedirectResponse("/login", 303)
        return page("chat") if request.cookies.get(CHAT) else RedirectResponse("/profile", 303)

    @app.get("/survey")
    def survey_page(request: Request):
        return page("survey") if inside(request) else RedirectResponse("/login", 303)

    @app.get("/privacy")
    def privacy_page() -> FileResponse:
        return page("privacy")

    # ---- 로그인과 투자성향 ----

    if door.kind == "google":
        @app.middleware("http")
        async def keys(request: Request, call_next):
            response = await call_next(request)
            door.hand_over(request, response)
            return response

        @app.get("/auth/google")
        def google(request: Request) -> Response:
            return door.start(request)

        @app.get("/auth/callback")
        def callback_page() -> FileResponse:
            """구글은 ID 토큰을 주소의 # 뒤에 붙여 준다. 서버에는 오지 않으므로 이 화면이 꺼내서 아래로 낸다."""
            return page("arrive")

        @app.post("/auth/callback")
        def callback(body: Arrived, request: Request, response: Response) -> dict:
            arrived = door.arrive(request, body.id_token, body.error)
            response.delete_cookie(NONCE, path="/auth")
            if arrived:
                response.delete_cookie(CHAT)
            return {"to": "/profile" if arrived else "/login?again"}

        @app.post("/api/leave")
        def leave(request: Request, response: Response, person: Signed) -> dict:
            """탈퇴. 로그인 기록과 투자성향, 상담을 모두 지운다."""
            door.erase(request)
            response.delete_cookie(CHAT)
            return {"ok": True}
    else:
        @app.get("/api/demo")
        def demo() -> list[dict]:
            return demo_accounts()

        @app.post("/api/login")
        def login(body: Login, request: Request, response: Response) -> dict:
            if not door.sign_in(body.login_id, body.password, request, response):
                raise HTTPException(401, WRONG)
            response.delete_cookie(CHAT)
            return {"ok": True}

    @app.post("/api/logout")
    def logout(request: Request, response: Response) -> dict:
        door.sign_out(request, response)
        response.delete_cookie(CHAT)
        return {"ok": True}

    @app.get("/api/me")
    def me(person: Signed) -> dict:
        c = person.customer
        state = diagnosis_state(c, today())
        return {"label": c.label, "about": f"{c.age} {c.job}".strip(), "risk_type": c.risk_type, "diagnosed_on": c.diagnosed_on, "state": state,
                "grades": allowed_range(c.risk_type) if c.risk_type else None, "guide": NO_DIAGNOSIS.get(state), "member": door.kind == "google"}

    @app.post("/api/profile")
    def profile(body: Profile, request: Request, response: Response, person: Signed) -> dict:
        state = diagnosis_state(person.customer, today())
        if state != "있음" or not body.unchanged:
            response.delete_cookie(CHAT)
            return {"ok": False, "text": NO_DIAGNOSIS.get(state, CHANGED)}
        if current(request, person) is None:
            open_talk(response)
        return {"ok": True}

    @app.post("/api/risk")
    def risk(body: Risk, request: Request, response: Response, person: Signed) -> dict:
        """회원이 고른 투자성향을 오늘 정한 것으로 적고 새 상담을 연다."""
        door.set_risk(request, body.risk_type)
        open_talk(response)
        return {"ok": True}

    @app.get("/api/survey")
    def survey(person: Signed) -> list[dict]:
        return [{"text": q.text, "help": q.help, "many": q.many, "options": [o.text for o in q.options]} for q in QUESTIONS]

    @app.post("/api/survey")
    def survey_result(body: Survey, person: Signed) -> dict:
        """결과만 알려 준다. 나이와 소득이 든 답은 어디에도 적지 않고, 회원이 시작하기를 누르면 /api/risk가 성향만 적는다."""
        try:
            result = judge(body.answers)
        except SurveyError as error:
            raise HTTPException(422, str(error)) from None
        return {"risk_type": result.risk_type, "why": result.why, "about": ABOUT[result.risk_type], "grades": allowed_range(result.risk_type)}

    # ---- 대화 ----

    @app.get("/api/chat")
    def chat(here: Talking) -> dict:
        return {**_view(seat(here.person.customer, here.kept.state, reading=True)), "busy": here.kept.busy, "pending": here.kept.pending}

    @app.post("/api/chat/new")
    def new_chat(response: Response, here: Talking) -> dict:
        open_talk(response)
        return {"ok": True}

    @app.post("/api/chat/say")
    def say(body: Said, here: Talking) -> StreamingResponse:
        """한 줄에 JSON 하나씩 보낸다. 단계가 끝날 때마다 step, 마지막에 done이나 error."""
        turn, events = here.take_turn(body.text), queue.Queue()

        def work() -> None:
            last = {"type": "error", "text": SERVER_DOWN}
            try:
                with going_on(here, turn) as chat:
                    names, seen = {p.product_id: p.product_name for p in chat.products}, []

                    def on_step(entry: LogEntry) -> None:
                        seen.append(step_view(entry, names))
                        events.put({"type": "step", **seen[-1]})
                    new = chat.say(body.text, on_step)
                    start = len(chat.messages) - len(new)
                    chat.steps[start] = seen
                last = {"type": "done", **_view(chat, start)}
            except Exception as error:   # 모델 서버가 꺼져 있어도 화면은 살아 있어야 한다
                print(f"상담 오류: {type(error).__name__}: {error!a}")
            finally:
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
    def choose(body: Choice, here: Talking) -> dict:
        turn = here.take_turn()
        try:
            with going_on(here, turn) as chat:
                new = chat.choose(body.product_id)
        except ValueError as error:
            raise HTTPException(409, str(error)) from None
        except Exception as error:   # 이해 확인 질문을 만들 모델이 꺼져 있다. 대화는 누르기 전으로 돌아가 있다
            print(f"상담 오류: {type(error).__name__}: {error!a}")
            raise HTTPException(503, SERVER_DOWN) from None
        return _view(chat, len(chat.messages) - len(new))

    @app.post("/api/chat/product")
    def add_product(body: NewProduct, here: Talking) -> dict:
        """발표용. 새로 나온 상품을 이 대화의 목록에만 넣는다."""
        turn = here.take_turn()
        try:
            with going_on(here, turn) as chat:
                chat.add_product(Product(
                    product_id=f"NEW-{len(chat.added) + 1}", category=body.category, product_type=body.kind, product_name=body.name, company="",
                    risk_grade=body.grade, principal_protected=body.protected, description=body.description))
        except SearchError:
            raise HTTPException(503, SERVER_DOWN) from None
        return {"name": body.name}

    @app.get("/api/talks")
    def talks(here: Talking) -> list[Head]:
        return here.person.talks.past(besides=here.kept.state.chat_id)

    @app.get("/api/talks/{chat_id}")
    def talk(chat_id: str, here: Talking) -> dict:
        try:
            found = here.person.talks.get(chat_id)
        except Unreadable:
            found = None
        if found is None:
            raise HTTPException(404)
        return {"created_at": found.state.created_at, "messages": [m.model_dump() for m in found.state.messages]}

    return app


def main() -> None:
    import uvicorn
    load_env()
    if os.environ.get("PRODUCT_FILE"):   # 상품 목록마다 지난 상담을 따로 둔다. 다른 목록의 상품이 섞여 나오지 않는다
        os.environ.setdefault("DECISION_LOG_DIR", "logs/disclosed")
    elif os.environ.get("PRODUCT_INDEX_PATH"):   # 가상 상품으로 켠 공개용 화면의 지난 상담에 실제 상품 이름이 나오지 않게 따로 둔다
        os.environ.setdefault("DECISION_LOG_DIR", "logs/real")
    uvicorn.run(create_app(), host="127.0.0.1", port=int(os.environ.get("UI_PORT", "7860")), log_level="warning")


if __name__ == "__main__":
    main()
