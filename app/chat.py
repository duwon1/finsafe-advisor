"""고객과 주고받는 상담 대화의 상태와 규칙(설계 5장). 화면(app/static)은 이것을 그리기만 한다.

AI가 만든 말은 스스로 검사를 거친 것만 Message에 담는다. 그 밖의 말은 모두 여기에 정해 둔 글이다.
"""
import os
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ValidationError

from agents.answer import answer_question
from agents.caution import find_cautions
from agents.extractor import extract_conditions
from agents.flow import consult
from agents.llm import LLM, LLMOutputError
from agents.needs import missing_needs, wants_insurance
from agents.self_check import customer_context
from agents.turn import read_turn
from app.decision_log import DEFAULT_LOG_DIR, STEP_CAUTION, DecisionLog, LogEntry
from core.models import Conditions, ConsultResult, Customer, NeedCheck, Product, Reason
from rules.fact_check import find_quote
from rules.suitability import is_suitable
from search.index import Retriever

STEP_CHOICE = "고객 선택"
STEP_ANSWER = "질문에 답하기"

MAX_QUESTIONS = 2
QUESTIONS = {   # 물을 차례대로. 키는 Conditions의 칸
    "period_months": "얼마 동안 넣어 두실 생각이세요?",
    "amount_won": "얼마 정도를 넣으실 생각이세요?",
    "purpose": "어디에 쓰실 돈인지 알려 주시겠어요?",
}
REPLIES = {     # 물은 것마다 눌러서 답할 말
    "period_months": ["1년", "3년", "5년", "잘 모르겠어요"],
    "amount_won": ["500만 원", "1천만 원", "3천만 원", "잘 모르겠어요"],
    "purpose": ["노후 자금", "목돈 마련", "여유 자금", "잘 모르겠어요"],
}
FIRST_WORDS = ["안전하게 굴릴 상품을 찾고 있어요", "퇴직금 3천만 원을 3년 맡기고 싶어요", "원금 보장되는 걸로 주세요", "주식형 펀드 넣어 주세요"]
SHOW_OR_NOT = ["네, 보여 주세요", "아니요, 괜찮아요"]
GREETING = "안녕하세요. 어떤 금융상품을 찾으세요? 기간이나 금액, 바라는 점을 편하게 말씀해 주세요."
RECOMMEND = "이 상품을 권해 드려요. 이유와 근거를 확인해 보세요."
GUIDE = "저는 금융상품 상담만 도와드릴 수 있어요. 찾는 상품이나 추천받은 상품에 대해 말씀해 주세요."
TRY_AGAIN = "말씀을 제대로 이해하지 못했어요. 조금 다르게 말씀해 주시겠어요?"
NOTHING_SHOWN = "아직 추천해 드린 상품이 없어요. 어떤 상품을 찾으시는지 먼저 말씀해 주세요."
WHICH_PRODUCT = "추천해 드린 상품 가운데 몇 번째 상품을 말씀하시는 건가요?"
NO_THANKS = "알겠습니다. 바라는 점을 다르게 말씀해 주시면 다시 찾아볼게요."
CHOSEN = "선택을 기록했어요. 이 서비스는 추천까지만 하고, 실제 가입은 하지 않아요."


class CardReason(Reason):
    original: bool = False        # AI의 말 대신 상품 설명의 문장을 보여 준 것


class Card(BaseModel):
    """추천한 상품 하나. 고객에게 보이는 것만 담는다."""
    product_id: str
    name: str
    grade: str
    reasons: list[CardReason]
    needs: list[NeedCheck] = []
    cautions: list[str] = []      # 꼭 알아야 할 점. 원금이 보장되지 않는다는 말은 AI와 상관없이 늘 맨 앞에 있다


class Message(BaseModel):
    role: Literal["고객", "AI"]
    text: str
    quote: str | None = None
    cards: list[Card] = []
    receipt: Card | None = None   # 고객이 고른 상품


class Talk(BaseModel):
    """저장해 둔 대화 하나. 지난 상담에서 다시 읽는다."""
    chat_id: str
    customer_id: str
    visitor: str = ""    # 상담한 브라우저의 표. 옛 기록에는 없다
    created_at: str
    messages: list[Message]


def _talks_dir() -> Path:
    return Path(os.environ.get("DECISION_LOG_DIR", DEFAULT_LOG_DIR)) / "chats"


def load_talks(customer_id: str, visitor: str) -> list[Talk]:
    """그 고객이 그 브라우저에서 한 지난 대화. 최근 것이 먼저다. 여럿이 같은 계정으로 들어와도 서로의 상담은 보이지 않는다."""
    if not visitor:
        return []
    talks = []
    for path in _talks_dir().glob("*.json"):
        try:
            talks.append(Talk.model_validate_json(path.read_text(encoding="utf-8")))
        except ValidationError:   # 쓰다가 꺼진 파일 하나 때문에 다른 대화까지 못 보게 하지 않는다
            continue
    return sorted((t for t in talks if (t.customer_id, t.visitor) == (customer_id, visitor)), key=lambda t: t.created_at, reverse=True)


class Chat:
    def __init__(self, customer: Customer, products: list[Product], llm: LLM, recommend_llm: LLM, judge_llm: LLM,
                 retriever: Retriever | None = None, visitor: str = ""):
        self.visitor = visitor
        self.chat_id, self.created_at = uuid4().hex, datetime.now().astimezone().isoformat()
        self.customer = customer
        self.products = list(products)   # 새 상품은 이 대화에서만 더해진다
        self.llm, self.recommend_llm, self.judge_llm = llm, recommend_llm, judge_llm
        self.retriever = retriever       # 없으면 상품을 모두 후보로 넘긴다
        self.messages: list[Message] = [Message(role="AI", text=GREETING)]
        self.phase: Literal["대화", "보여 줄까요"] = "대화"
        self.wishes: list[str] = []        # 원하는 것을 말한 고객의 말. 이어 붙여 조건을 읽는다
        self.asked: list[str] = []         # 이미 물은 칸
        self.shown: list[Card] = []        # 고객에게 보여 준 추천
        self.cautions: dict[str, list[str]] = {}   # 상품마다 찾아 둔 주의할 점. 상품 설명만 보고 정해져 다시 찾지 않는다
        self.offered: list[Card] = []      # 요구에 맞지 않아, 보여 줄지 먼저 물은 추천
        self.result: ConsultResult | None = None
        self.log: DecisionLog | None = None

    def add_product(self, product: Product) -> None:
        if any(p.product_id == product.product_id for p in self.products):
            raise ValueError(f"이미 있는 상품 번호입니다: {product.product_id}")
        if self.retriever:
            self.retriever = self.retriever.plus(product)
        self.products.append(product)

    def save(self) -> Path:
        path = _talks_dir() / f"{self.chat_id}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        talk = Talk(chat_id=self.chat_id, customer_id=self.customer.customer_id, visitor=self.visitor, created_at=self.created_at, messages=self.messages)
        path.write_text(talk.model_dump_json(indent=2), encoding="utf-8")
        return path

    def say(self, text: str, on_step: Callable[[LogEntry], None] | None = None) -> list[Message]:
        """고객이 말한다. 이번에 새로 나온 AI의 말을 돌려준다. 모델을 부르지 못하거나 저장하지 못하면 대화는 말하기 전으로 돌아간다."""
        before = {name: list(value) if isinstance(value, list) else value for name, value in vars(self).items()}
        try:
            new = self._hear(text, on_step)
            self.save()
        except Exception:
            vars(self).update(before)
            raise
        return new

    def _hear(self, text: str, on_step) -> list[Message]:
        last = self.messages[-1].text
        self.messages.append(Message(role="고객", text=text))
        if self.customer.risk_type is None:
            return self._recommend(text, Conditions(), on_step)
        turn = read_turn(text, last, [card.name for card in self.shown], self.llm)
        if self.phase == "보여 줄까요" and turn.kind in ("좋아요", "그냥 추천"):
            return self._show(self.offered, on_step)
        if turn.kind == "싫어요" and self._new_wish(text):   # "아니요, 1년만 할게요"처럼 거절하면서 새로 바라는 것을 말한다
            turn.kind = "원하는 것"
        if turn.kind == "싫어요":
            self.phase, self.offered = "대화", []
            return self._reply(NO_THANKS)
        if turn.kind == "그 밖" or turn.kind == "좋아요":
            return self._reply(GUIDE)
        if turn.kind in ("상품 질문", "고름"):
            if not self.shown:
                return self._reply(NOTHING_SHOWN)
            number = turn.product_number or (1 if len(self.shown) == 1 else None)
            if number is None:
                return self._reply(WHICH_PRODUCT)
            card = self.shown[number - 1]
            return self.choose(card.product_id) if turn.kind == "고름" else self._answer(text, card, on_step)
        return self._wish(text, turn.kind == "그냥 추천" and bool(self.asked), on_step)   # 묻기도 전에 "하나 추천해 줘"라고 한 것은 그냥 추천이 아니다

    def choose(self, product_id: str) -> list[Message]:
        card = next((card for card in self.shown if card.product_id == product_id), None)
        if card is None:
            raise ValueError("지금 고를 수 있는 상품이 아닙니다")
        self.log.add(STEP_CHOICE, card.name, detail={"product_id": product_id})
        self.log.record_approval(True)
        self.log.save()
        new = self._reply(CHOSEN, receipt=card)
        self.save()
        return new

    def suggestions(self) -> list[str]:
        """입력 칸 위에 버튼으로 둘 말."""
        if self.customer.risk_type is None:
            return []
        if self.phase == "보여 줄까요":
            return SHOW_OR_NOT
        field = next((f for f, question in QUESTIONS.items() if question == self.messages[-1].text), None)
        if field:
            return REPLIES[field]
        if self.shown:
            return ["1번은 손실이 날 수 있어요?", f"{min(2, len(self.shown))}번은 중간에 찾을 수 있어요?", "더 안전한 상품으로 다시 찾아 주세요"]
        return FIRST_WORDS

    # ---- 안에서 쓰는 것 ----

    def _reply(self, text: str, **extra) -> list[Message]:
        self.messages.append(Message(role="AI", text=text, **extra))
        return self.messages[-1:]

    def _new_wish(self, text: str) -> bool:
        try:
            return any(value is not None for value in extract_conditions(text, self.llm).model_dump().values())
        except LLMOutputError:
            return False

    def _candidates(self, question: str) -> list[Product]:
        """등급도 원금 보장도 없는 보험은 아플 때를 위한 상품이지 돈을 맡겨 불리는 상품이 아니다. 보험을 찾는 고객에게만 권한다."""
        money = [p for p in self.products if p.category != "보험" or p.risk_grade is not None or p.principal_protected]
        return money if len(money) == len(self.products) or not wants_insurance(question, self.llm) else self.products

    def _wish(self, text: str, hurry: bool, on_step) -> list[Message]:
        self.wishes.append(text)
        question = "\n".join(self.wishes)
        try:
            conditions = extract_conditions(question, self.llm)
        except LLMOutputError:
            self.wishes.pop()
            return self._reply(TRY_AGAIN)
        if not hurry and len(self.asked) < MAX_QUESTIONS:
            field = next((f for f in QUESTIONS if f not in self.asked and getattr(conditions, f) is None), None)
            if field:
                self.asked.append(field)
                return self._reply(QUESTIONS[field])
        return self._recommend(question, conditions, on_step)

    def _recommend(self, question: str, conditions: Conditions, on_step) -> list[Message]:
        candidates = self._candidates(question) if self.customer.risk_type else self.products   # 진단이 없으면 고르지 않고 안내만 한다
        result = consult(self.customer, question, candidates, self.llm, recommend_llm=self.recommend_llm,
                         judge_llm=self.judge_llm, retriever=self.retriever, conditions=conditions, on_step=on_step)
        log = DecisionLog.model_validate(result.log)
        log.save()
        if result.status == "오류":   # 앞서 권한 상품은 그대로 고를 수 있고, 같은 말을 다시 해도 두 번 쌓이지 않는다
            del self.wishes[-1:]
            return self._reply(result.message)
        self.result, self.log = result, log
        self.shown, self.offered, self.phase = [], [], "대화"
        if result.status != "추천":
            return self._reply(result.message)
        cards = [self._card(rec.product_id, rec.reasons) for rec in result.recommendations]
        cards.sort(key=lambda card: sum(need.answer != "맞음" for need in card.needs))   # 꼭 원하는 것을 채우는 상품부터
        missing = missing_needs(result)
        if missing:
            self.offered, self.phase = cards, "보여 줄까요"
            names = ", ".join(f"'{need}'" for need in missing)
            return self._reply(f"제가 고른 상품 가운데 {names}에 맞는다고 확인된 것이 없어요. "
                               "꼭 필요하시면 다른 상품은 맞지 않을 수 있어요. 그래도 보여 드릴까요?")
        return self._show(cards, on_step)

    def _show(self, cards: list[Card], on_step) -> list[Message]:
        self.log._on_step = on_step
        for card in cards:
            product = next(p for p in self.products if p.product_id == card.product_id)
            if card.product_id not in self.cautions:
                self.cautions[card.product_id] = find_cautions(product, self.judge_llm).lines
            card.cautions = self.cautions[card.product_id]
            card.reasons = [r for r in card.reasons if not any(find_quote(r.text, w) for w in card.cautions)] or card.reasons
            self.log.add(STEP_CAUTION, f"{len(card.cautions)}개", detail={"product_id": card.product_id, "cautions": card.cautions})
        self.log._on_step = None
        self.log.save()
        self.shown, self.offered, self.phase = cards, [], "대화"
        return self._reply(self._refused_kind() + RECOMMEND, cards=cards)

    def _refused_kind(self) -> str:
        """고객이 말한 종류가 투자성향 때문에 모두 빠졌으면 그렇다고 먼저 말한다."""
        kind = self.result.conditions.product_type if self.result.conditions else None
        of_kind = [p for p in self.products if p.product_type == kind]
        if not of_kind or any(is_suitable(self.customer.risk_type, p) for p in of_kind):
            return ""
        return (f"말씀하신 {kind} 상품은 고객님의 투자성향({self.customer.risk_type})보다 위험해서 권해 드릴 수 없어요. "
                "대신 성향에 맞는 상품을 찾았어요. ")

    def _card(self, product_id: str, reasons: list[Reason]) -> Card:
        product = next(p for p in self.products if p.product_id == product_id)
        grade = "위험등급 없음" if product.risk_grade is None else f"위험 {product.risk_grade}등급"
        return Card(product_id=product_id, name=product.product_name, grade=grade,
                    reasons=[CardReason(text=r.text, quote=r.quote, original=r.text == r.quote) for r in reasons],
                    needs=[n for n in self.result.need_checks if n.product_id == product_id])

    def _answer(self, text: str, card: Card, on_step) -> list[Message]:
        product = next(p for p in self.products if p.product_id == card.product_id)
        context = customer_context(self.customer, "\n".join(self.wishes), self.result.conditions)
        answer = answer_question(text, product, context, self.llm, self.judge_llm)
        self.log._on_step = on_step
        self.log.add(STEP_ANSWER, answer.check.shown if answer.check else "정보에 없음",
                     detail={"product_id": card.product_id, "question": text,
                             "checks": [answer.check.model_dump()] if answer.check else []})
        self.log._on_step = None
        self.log.save()
        original = answer.check is not None and answer.check.shown == "원문"   # 답 자체가 상품 설명의 문장이라 근거를 되풀이하지 않는다
        return self._reply(answer.text, quote=None if original else answer.quote)
