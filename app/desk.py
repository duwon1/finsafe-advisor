"""상담 창구. 요청을 보고 누가 왔는지, 지금 하는 상담이 무엇인지 찾아 주고, 상담을 이어 갈 자리를 만든다. 요청 사이에 기억하는 것이 없다."""
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from functools import cache
from uuid import uuid4

from fastapi import HTTPException, Request, Response

from agents.llm import LLM
from app.catalog import Catalog
from app.chat import Chat, TalkState
from app.door import Door, Person, today
from app.talks import Kept, Turn, Unreadable
from core.models import Customer
from rules.diagnosis import diagnosis_state

CHAT = "finsafe_chat"   # 지금 하는 상담의 번호
BUSY = "답변을 준비하고 있습니다. 잠시만 기다려 주세요."
ENOUGH = "오늘 이용할 수 있는 횟수를 모두 사용했습니다. 내일 다시 이용해 주세요."

Models = tuple[LLM, LLM, LLM, LLM]   # 말과 조건을 읽는 모델, 상품을 고르는 모델, 주의할 점과 꼭 원하는 것을 보는 모델, 설명하는 모델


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


class Desk:
    def __init__(self, door: Door, catalog: Catalog, make_models: Callable[[], Models]):
        self.door, self.catalog, self.models = door, catalog, cache(make_models)

    # ---- 누가 왔나 (주소마다 Depends로 부른다) ----

    def signed(self, request: Request) -> Person:
        person = self.door.who(request)
        if person is None:
            raise HTTPException(401)
        return person

    def talking(self, request: Request) -> Here:
        person = self.signed(request)
        kept = self.current(request, person)
        if kept is None:
            raise HTTPException(403)
        return Here(person, kept)

    def speaking(self, request: Request) -> Here:
        """모델을 부르는 주소만 이것으로 받는다. 보기만 하는 것은 세지 않는다."""
        here = self.talking(request)
        if not self.door.count_use(request):
            raise HTTPException(429, ENOUGH)
        return here

    # ---- 상담 ----

    def current(self, request: Request, person: Person) -> Kept | None:
        """이어 갈 수 있는 지금 상담. 투자성향을 확인하지 않았거나 그 뒤에 성향이 바뀌었으면 없다."""
        chat_id = request.cookies.get(CHAT)
        if not chat_id or diagnosis_state(person.customer, today()) != "있음":
            return None
        try:
            kept = person.talks.get(chat_id)
        except Unreadable:   # 새 상담을 열게 한다
            return None
        if kept is None:   # 아직 한마디도 하지 않은 상담이다
            chat = self.seat(person.customer)
            chat.chat_id = chat_id
            return Kept(state=chat.state())
        return kept if self.fits(person, kept) else None

    @staticmethod
    def fits(person: Person, kept: Kept) -> bool:
        """지금의 투자성향으로 한 상담인지. 예전 성향으로 권한 상품을 고르면 안 된다."""
        return kept.state.risk_type == person.customer.risk_type

    def open_talk(self, response: Response, chat_id: str | None = None) -> None:
        """지금 하는 상담의 번호를 바꾼다. chat_id가 없으면 새 상담이고, 고객이 말하기 전에는 아무 데도 적지 않는다."""
        response.set_cookie(CHAT, chat_id or str(uuid4()), httponly=True, samesite="lax", secure=self.door.secure)

    def seat(self, customer: Customer, state: TalkState | None = None, reading: bool = False) -> Chat:
        """reading: 보기만 한다. 검색기를 붙이지 않아, 넣은 상품이 있어도 검색 모델을 부르지 않는다."""
        chat = Chat(customer, self.catalog.products, *self.models(), retriever=None if reading else self.catalog.retriever)
        if state:
            chat.resume(state)
        return chat

    @contextmanager
    def going_on(self, here: Here, turn: Turn) -> Iterator[Chat]:
        """상담을 이어 갈 자리를 만들고, 하는 일이 끝나면 넣는다. 잘 안되면 하기 전으로 되돌리고 차례를 돌려준다."""
        talks = here.person.talks
        try:
            chat = self.seat(here.person.customer, turn.state)
            yield chat
            if not talks.save(chat.state(), turn):
                raise TimeoutError("답이 너무 늦어 차례가 넘어갔다")
        except Exception:
            with suppress(Exception):   # 되돌리지도 못하면 시간이 지나 차례가 풀린다. 처음의 까닭을 알린다
                talks.save(turn.state, turn)
            raise
