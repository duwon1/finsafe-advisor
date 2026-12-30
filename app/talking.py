"""상담의 주소. 대화 규칙은 app/chat.py에, 상담을 두는 곳은 app/talks.py에 있다."""
import json
import queue
import threading
from collections.abc import Iterator
from contextlib import suppress
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, StringConstraints

from app.chat import Chat, NotOffered
from app.desk import Desk, Here
from app.members import about
from app.steps import step_view
from app.supabase import Unreachable
from app.talks import Kept, Unreadable
from core.decision_log import LogEntry
from core.models import Product
from search.embedder import SearchError

SERVER_DOWN = "지금은 상담할 수 없습니다. 잠시 후 다시 시도해 주세요."
NO_TALK = "이 상담 내역은 불러올 수 없습니다."
MOVED = "다른 창에서 새 상담을 시작했거나 다른 상담을 열었습니다. 이 상담에서 다시 말씀해 주세요."
OTHER_RISK = "투자성향이 바뀌기 전의 상담이라 이어서 상담할 수 없습니다. 새 상담을 이용해 주세요."

Words = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]


class Said(BaseModel):
    text: Words
    chat_id: str | None = None   # 화면이 보고 있는 상담. 지금 상담은 쿠키로 정해져 다른 창에서 바뀔 수 있다


class Choice(BaseModel):
    product_id: str
    chat_id: str | None = None


class NewProduct(BaseModel):
    name: Words
    category: Literal["예금", "증권", "보험"]
    kind: Words
    grade: int | None = Field(default=None, ge=1, le=6)
    protected: bool
    description: Words


def _view(chat: Chat, start: int = 0) -> dict:
    """start번째 말부터 화면에 보낼 것."""
    messages = [{**m.model_dump(), "steps": chat.steps.get(n, [])} for n, m in enumerate(chat.messages)][start:]
    return {"messages": messages, "suggestions": chat.suggestions(), "choosable": [card.product_id for card in chat.shown]}


def _same_talk(chat_id: str | None, here: Here) -> None:
    if chat_id not in (None, here.kept.state.chat_id):
        raise HTTPException(409, MOVED)


def _found(here: Here, chat_id: str) -> Kept:
    with suppress(Unreadable):
        if found := here.person.talks.get(chat_id):
            return found
    raise HTTPException(404, NO_TALK)


def _failed(error: Exception) -> None:
    print(f"상담 오류: {type(error).__name__}: {error!a}")


def routes(desk: Desk) -> APIRouter:
    router = APIRouter()
    Talking = Annotated[Here, Depends(desk.talking)]

    @router.get("/api/chat")
    def chat(here: Talking) -> dict:
        """상담 화면을 열 때 필요한 것을 한 번에 준다. 요청마다 회원을 다시 확인해서, 나누면 Supabase에 그만큼 더 다녀온다."""
        kept, talks = here.kept, None
        if not kept.busy:   # 답을 기다리며 되풀이해 물을 때는 목록을 읽지 않는다
            with suppress(Unreachable):   # 목록 하나 때문에 지금 하는 상담까지 못 보게 하지 않는다
                talks = here.person.talks.past(besides=kept.state.chat_id)
        return {**_view(desk.seat(here.person.customer, kept.state, reading=True)), "chat_id": kept.state.chat_id, "busy": kept.busy, "pending": kept.pending,
                "me": about(here.person, desk.door.kind == "google"), "talks": talks}

    @router.post("/api/chat/new")
    def new_chat(response: Response, here: Talking) -> dict:
        desk.open_talk(response)
        return {"ok": True}

    @router.post("/api/chat/wake", dependencies=[Depends(desk.signed)])
    def wake() -> dict:
        """상담 화면이 열릴 때 부른다. AI 서버는 쉬다가 요청이 오면 켜져서, 고객이 첫 말을 쓰는 동안 켜 둔다."""
        try:
            desk.models()[0].wake()
        except Exception as error:   # 못 깨워도 상담 화면은 쓸 수 있어야 한다
            _failed(error)
            return {"awake": False}
        return {"awake": True}

    @router.post("/api/chat/say")
    def say(body: Said, here: Talking) -> StreamingResponse:
        """한 줄에 JSON 하나씩 보낸다. 단계가 끝날 때마다 step, 마지막에 done이나 error."""
        _same_talk(body.chat_id, here)
        turn, events = here.take_turn(body.text), queue.Queue()

        def work() -> None:
            last = {"type": "error", "text": SERVER_DOWN}
            try:
                with desk.going_on(here, turn) as chat:
                    names, seen = {p.product_id: p.product_name for p in chat.products}, []

                    def on_step(entry: LogEntry) -> None:
                        seen.append(step_view(entry, names))
                        events.put({"type": "step", **seen[-1]})
                    new = chat.say(body.text, on_step)
                    start = len(chat.messages) - len(new)
                    chat.steps[start] = seen
                last = {"type": "done", **_view(chat, start)}
            except Exception as error:   # 모델 서버가 꺼져 있어도 화면은 살아 있어야 한다
                _failed(error)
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

    @router.post("/api/chat/choose")
    def choose(body: Choice, here: Talking) -> dict:
        _same_talk(body.chat_id, here)
        turn = here.take_turn()
        try:
            with desk.going_on(here, turn) as chat:
                new = chat.choose(body.product_id)
        except NotOffered as error:   # ValueError를 모두 받으면 JSON이 아닌 답을 읽다 난 오류의 영어 글이 고객에게 보인다
            raise HTTPException(409, str(error)) from None
        except Exception as error:   # 이해 확인 질문을 만들 모델이 꺼져 있다. 대화는 누르기 전으로 돌아가 있다
            _failed(error)
            raise HTTPException(503, SERVER_DOWN) from None
        return _view(chat, len(chat.messages) - len(new))

    @router.get("/api/talks/{chat_id}")
    def talk(chat_id: str, here: Talking) -> dict:
        found = _found(here, chat_id)
        return {"created_at": found.state.created_at, "messages": [m.model_dump() for m in found.state.messages]}

    @router.post("/api/talks/{chat_id}/open")
    def open_past(chat_id: str, response: Response, here: Talking) -> dict:
        """지난 상담을 지금 상담으로 한다. 예전 성향으로 한 상담이면 잇지 않고 까닭을 준다."""
        if not desk.fits(here.person, _found(here, chat_id)):
            return {"ok": False, "text": OTHER_RISK}
        desk.open_talk(response, chat_id)
        return {"ok": True}

    @router.post("/api/talks/{chat_id}/delete")
    def delete(chat_id: str, response: Response, here: Talking) -> dict:
        with suppress(Unreadable):
            if here.person.talks.delete(chat_id):
                if chat_id == here.kept.state.chat_id:
                    desk.open_talk(response)
                return {"ok": True}
        raise HTTPException(404, NO_TALK)

    return router


def practice_routes(desk: Desk) -> APIRouter:
    """발표할 때만 여는 주소. 인터넷에 올린 사이트에는 없다."""
    router = APIRouter()

    @router.post("/api/chat/product")
    def add_product(body: NewProduct, here: Annotated[Here, Depends(desk.talking)]) -> dict:
        """발표용. 새로 나온 상품을 이 대화의 목록에만 넣는다."""
        turn = here.take_turn()
        try:
            with desk.going_on(here, turn) as chat:
                chat.add_product(Product(
                    product_id=f"NEW-{len(chat.added) + 1}", category=body.category, product_type=body.kind, product_name=body.name, company="",
                    risk_grade=body.grade, principal_protected=body.protected, description=body.description))
        except SearchError:
            raise HTTPException(503, SERVER_DOWN) from None
        return {"name": body.name}

    return router
