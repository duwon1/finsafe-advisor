"""고객과 주고받는 상담 대화의 상태와 규칙. 화면(app/static)은 이것을 그리기만 한다.

추천하기까지는 docs/specs/2026-12-23-self-judging-chat-design.md, 추천한 뒤는 docs/specs/2026-12-24-after-recommendation-design.md를 따른다.
AI가 만든 말은 근거가 상품 정보나 낱말 풀이에 있는 것만 Message에 담는다. 이해 확인의 보기는 AI가 손해 문장을 줄인 말이라 숫자와 한자만 보고,
대신 원문을 함께 보여 준다. 그 밖의 말은 모두 여기에 정해 둔 글이다.
"""
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel

from agents.caution import Cautions, find_cautions
from agents.explain import Source, answer, compare
from agents.extractor import extract_conditions
from agents.flow import consult, model_name
from agents.llm import LLM, LLMOutputError
from agents.needs import missing_needs, wants_insurance
from agents.turn import Turn, read_turn
from agents.understanding import read_choice
from app.cards import Card, Summary, fit_points, grade_words, kind_line, risk_order
from app.decision_log import STEP_CAUTION, DecisionLog, LogEntry
from app.quiz import UNSURE, Quiz, make_quiz, once_more
from core.fixtures import load_terms
from core.models import Conditions, ConsultResult, Customer, Product, RiskType
from rules.suitability import LOWEST_RISK_GRADE, is_suitable
from search.index import Retriever

STEP_COMPARE = "상품 견주기"
STEP_ANSWER = "질문에 답하기"
STEP_QUIZ = "이해 확인"
STEP_CHOICE = "고객 선택"

TERMS = load_terms()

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
FOUND = {1: "상품 하나를 찾았어요.", 2: "두 상품을 찾았어요.", 3: "세 상품을 찾았어요.", 4: "네 상품을 찾았어요."}
ASK_WHICH = {1: "궁금한 점을 편하게 물어보세요.", 2: "어느 쪽이 궁금하세요?"}
AMONG = {2: "둘", 3: "셋", 4: "넷"}
GUIDE = "저는 금융상품 상담만 도와드릴 수 있어요. 찾는 상품이나 추천받은 상품에 대해 말씀해 주세요."
TRY_AGAIN = "말씀을 제대로 이해하지 못했어요. 조금 다르게 말씀해 주시겠어요?"
NOTHING_SHOWN = "아직 추천해 드린 상품이 없어요. 어떤 상품을 찾으시는지 먼저 말씀해 주세요."
WHICH_PRODUCT = "추천해 드린 상품 가운데 몇 번째 상품을 말씀하시는 건가요?"
NO_THANKS = "알겠습니다. 바라는 점을 다르게 말씀해 주시면 다시 찾아볼게요."
NOT_WRITTEN = "상품 정보에 없어요. 판매사에 물어보실 것에 적어 둘게요."
CANNOT_ANSWER = "그건 제가 답할 수 없어요. 상품 정보에 있는 것만 말씀드려요."
NOT_CHECKED = "지금은 확인하지 못했어요. 다시 한번 물어봐 주세요."   # 답을 읽지 못했거나 근거를 찾지 못했다. 정보에 없는 것과 다르다
WHY_THESE = "조건에 맞는 후보 가운데 AI가 골랐어요. 고른 까닭을 따로 적지는 않아요."
BEFORE_CHOOSING = "정하시기 전에 하나만 여쭤볼게요."
ONCE_MORE = "상품에 적힌 글을 보시고 한 번만 더 골라 주세요."
PICK_ONE = "보기 가운데 하나를 골라 주세요."
SUMMED = "상담 내용을 정리했어요. 가입은 하지 않았어요."


class Message(BaseModel):
    role: Literal["고객", "AI"]
    text: str
    sources: list[Source] = []        # 말의 근거가 된 원문
    cards: list[Card] = []
    options: list[str] = []           # 이해 확인의 보기
    summary: Summary | None = None    # 상품을 정한 뒤의 상담 요약


class TalkState(BaseModel):
    """상담을 이어 가는 데 필요한 모든 것. 서버는 요청마다 이것을 꺼내 이어 가고 다시 넣는다(app/talks.py)."""
    chat_id: str
    created_at: str
    messages: list[Message]
    phase: Literal["대화", "보여 줄까요"] = "대화"
    wishes: list[str] = []
    asked: list[str] = []
    shown: list[Card] = []
    offered: list[Card] = []
    cautions: dict[str, Cautions] = {}
    quiz: Quiz | None = None
    to_ask: list[str] = []
    summary: Summary | None = None
    result: ConsultResult | None = None
    log: DecisionLog | None = None
    added: list[Product] = []                # 이 대화에만 넣은 새 상품
    steps: dict[int, list[dict]] = {}        # 몇 번째 말의 확인 과정인지
    risk_type: RiskType | None = None        # 상담할 때의 투자성향. 지금과 다르면 서버가 이 상담을 잇지 않는다

    @property
    def title(self) -> str | None:
        """고객의 첫말. 아직 말하지 않았으면 없다."""
        return next((m.text for m in self.messages if m.role == "고객"), None)


class Chat:
    """llm은 고객의 말을 읽고, recommend_llm은 상품을 고르고, judge_llm은 주의할 점과 꼭 원하는 것을 보고, explain_llm은 설명한다."""

    def __init__(self, customer: Customer, products: list[Product], llm: LLM, recommend_llm: LLM, judge_llm: LLM, explain_llm: LLM,
                 retriever: Retriever | None = None):
        self.chat_id, self.created_at = str(uuid4()), datetime.now().astimezone().isoformat()
        self.customer = customer
        self.products = list(products)   # 새 상품은 이 대화에서만 더해진다
        self.added: list[Product] = []
        self.steps: dict[int, list[dict]] = {}   # 서버가 적는다. 몇 번째 말의 확인 과정인지
        self.llm, self.recommend_llm, self.judge_llm, self.explain_llm = llm, recommend_llm, judge_llm, explain_llm
        self.retriever = retriever       # 없으면 상품을 모두 후보로 넘긴다
        self.messages: list[Message] = [Message(role="AI", text=GREETING)]
        self.phase: Literal["대화", "보여 줄까요"] = "대화"
        self.wishes: list[str] = []        # 원하는 것을 말한 고객의 말. 이어 붙여 조건을 읽는다
        self.asked: list[str] = []         # 이미 물은 칸
        self.shown: list[Card] = []        # 고객에게 보여 준 추천
        self.cautions: dict[str, Cautions] = {}   # 상품마다 찾아 둔 주의할 점. 상품 설명만 보고 정해져 다시 찾지 않는다
        self.quiz: Quiz | None = None      # 답을 기다리는 이해 확인 질문
        self.to_ask: list[str] = []        # 상품 정보에 없어서 판매사에 물어볼 것
        self.summary: Summary | None = None   # 마지막으로 보여 준 상담 요약
        self.offered: list[Card] = []      # 요구에 맞지 않아, 보여 줄지 먼저 물은 추천
        self.result: ConsultResult | None = None
        self.log: DecisionLog | None = None

    def add_product(self, product: Product) -> None:
        if any(p.product_id == product.product_id for p in self.products):
            raise ValueError(f"이미 있는 상품 번호입니다: {product.product_id}")
        if self.retriever:
            self.retriever = self.retriever.plus(product)
        self.products.append(product)
        self.added.append(product)

    def state(self) -> TalkState:
        return TalkState(**{name: getattr(self, name) for name in TalkState.model_fields if name != "risk_type"}, risk_type=self.customer.risk_type).model_copy(deep=True)

    def resume(self, state: TalkState) -> None:
        """꺼낸 상담을 이어 간다. 새로 만든 대화에만 쓴다."""
        state = state.model_copy(deep=True)
        for product in state.added:
            self.add_product(product)
        for name in TalkState.model_fields:
            if name not in ("added", "risk_type"):
                setattr(self, name, getattr(state, name))

    def say(self, text: str, on_step: Callable[[LogEntry], None] | None = None) -> list[Message]:
        """고객이 말한다. 이번에 새로 나온 AI의 말을 돌려준다."""
        return self._or_undo(lambda: self._hear(text, on_step))

    def choose(self, product_id: str) -> list[Message]:
        """고객이 상품의 버튼을 누른다. 대화에 남도록 고객의 말도 함께 돌려준다."""
        number = next((n for n, card in enumerate(self.shown, 1) if card.product_id == product_id), None)
        if number is None:
            raise ValueError("지금 고를 수 있는 상품이 아닙니다")

        def press() -> list[Message]:
            self.messages.append(Message(role="고객", text=f"{number}번으로 할게요"))
            return [self.messages[-1], *self._choose(self.shown[number - 1])]
        return self._or_undo(press)

    def suggestions(self) -> list[str]:
        """입력 칸 위에 버튼으로 둘 말."""
        if self.customer.risk_type is None or self.quiz:   # 이해 확인의 보기는 말풍선 안에 있다
            return []
        if self.phase == "보여 줄까요":
            return SHOW_OR_NOT
        field = next((f for f, question in QUESTIONS.items() if question == self.messages[-1].text), None)
        if field:
            return REPLIES[field]
        if self.shown:
            compare_all = [f"{AMONG[len(self.shown)]} 중 뭐가 더 안전해요?"] if len(self.shown) > 1 else []
            return ["1번 자세히 알려 주세요", "수수료가 얼마예요?", *compare_all, "더 안전한 상품으로 다시 찾아 주세요"]
        return FIRST_WORDS

    # ---- 안에서 쓰는 것 ----

    def _or_undo(self, work: Callable[[], list[Message]]) -> list[Message]:
        """모델을 부르지 못하면 대화는 하기 전으로 돌아간다."""
        before = {name: list(value) if isinstance(value, list) else value for name, value in vars(self).items()}
        try:
            new = work()
        except Exception:
            vars(self).update(before)
            raise
        return new

    @contextmanager
    def _telling(self, on_step) -> Iterator[None]:
        """추천이 끝난 뒤의 단계도 화면에 알리고 같은 판단 기록에 적는다."""
        self.log._on_step = on_step
        try:
            yield
        finally:
            self.log._on_step = None

    def _reply(self, text: str, **extra) -> list[Message]:
        self.messages.append(Message(role="AI", text=text, **extra))
        return self.messages[-1:]

    def _product(self, product_id: str) -> Product:
        return next(p for p in self.products if p.product_id == product_id)

    def _hear(self, text: str, on_step) -> list[Message]:
        last = self.messages[-1].text
        self.messages.append(Message(role="고객", text=text))
        if self.customer.risk_type is None:
            return self._recommend(text, Conditions(), on_step)
        if self.quiz and text in self.quiz.options:   # 버튼을 눌렀다
            return self._mark(text, on_step)
        turn = read_turn(text, last, [card.name for card in self.shown], self.llm)
        if self.quiz:
            asked = [card.product_id for card in self.shown].index(self.quiz.product_id) + 1
            other = turn.kind == "고름" and turn.product_number not in (None, asked)   # "2번으로 할게요"의 번호를 보기로 읽지 않게 먼저 본다
            choice = None if other else read_choice(text, self.quiz.question, self.quiz.options, self.explain_llm)
            if choice is not None:
                return self._mark(self.quiz.options[choice], on_step)
            # 보기를 고른 말이 아니다. 틀린 것으로 세지 않고 그 말을 들어준다
            if turn.kind == "상품 질문":
                return [*self._answer(text, on_step, turn.product_number), *self._ask_again()]
            if turn.kind in ("그 밖", "좋아요", "그냥 추천") or turn.kind == "고름" and not other:
                return self._ask_again()
            self.quiz = None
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
            if turn.kind == "상품 질문":
                return self._answer(text, on_step, turn.product_number)
            number = self._number(turn)
            return self._reply(WHICH_PRODUCT) if number is None else self._choose(self.shown[number - 1], on_step)
        return self._wish(text, turn.kind == "그냥 추천" and bool(self.asked), on_step)   # 묻기도 전에 "하나 추천해 줘"라고 한 것은 그냥 추천이 아니다

    def _number(self, turn: Turn) -> int | None:
        return turn.product_number or (1 if len(self.shown) == 1 else None)

    def _new_wish(self, text: str) -> bool:
        try:
            return any(value is not None for value in extract_conditions(text, self.llm).model_dump().values())
        except LLMOutputError:
            return False

    def _candidates(self, question: str) -> list[Product]:
        """등급도 원금 보장도 없는 보험은 아플 때를 위한 상품이지 돈을 맡겨 불리는 상품이 아니다. 보험을 찾는 고객에게만 권한다."""
        money = [p for p in self.products if p.category != "보험" or p.risk_grade is not None or p.principal_protected]
        return money if len(money) == len(self.products) or not wants_insurance(question, self.llm) else self.products

    # ---- 추천하기 ----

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
                         judge_llm=self.judge_llm, retriever=self.retriever, conditions=conditions, pick_only=True, on_step=on_step)
        log = DecisionLog.model_validate(result.log)
        if result.status == "오류":   # 앞서 권한 상품은 그대로 고를 수 있고, 같은 말을 다시 해도 두 번 쌓이지 않는다
            del self.wishes[-1:]
            return self._reply(result.message)
        self.result, self.log = result.model_copy(update={"log": {}}), log   # 같은 기록을 두 번 저장하지 않는다
        self.shown, self.offered, self.to_ask, self.summary, self.phase = [], [], [], None, "대화"
        if result.status != "추천":
            return self._reply(result.message)
        cards = [self._card(product_id) for product_id in result.picked]
        # 꼭 원하는 것을 채우는 상품부터, 같으면 위험한 것부터
        cards.sort(key=lambda card: (sum(need.answer != "맞음" for need in card.needs), self._product(card.product_id).risk_grade or LOWEST_RISK_GRADE + 1))
        missing = missing_needs(result)
        if missing:
            self.offered, self.phase = cards, "보여 줄까요"
            names = ", ".join(f"'{need}'" for need in missing)
            return self._reply(f"제가 고른 상품 가운데 {names}에 맞는다고 확인된 것이 없어요. "
                               "꼭 필요하시면 다른 상품은 맞지 않을 수 있어요. 그래도 보여 드릴까요?")
        return self._show(cards, on_step)

    def _card(self, product_id: str) -> Card:
        product = self._product(product_id)
        return Card(product_id=product_id, name=product.product_name, grade=grade_words(product),
                    fits=fit_points(product, self.result.conditions, self.customer.risk_type),
                    needs=[n for n in self.result.need_checks if n.product_id == product_id])

    def _show(self, cards: list[Card], on_step) -> list[Message]:
        products = [self._product(card.product_id) for card in cards]
        with self._telling(on_step):
            for card, product in zip(cards, products):
                if card.product_id not in self.cautions:
                    self.cautions[card.product_id] = find_cautions(product, self.judge_llm)
                card.cautions = self.cautions[card.product_id].lines
                self.log.add(STEP_CAUTION, f"{len(card.cautions)}개", detail={"product_id": card.product_id, "cautions": card.cautions})
            compared = compare(products, self.explain_llm)
            self.log.add(STEP_COMPARE, f"{len(products)}개", detail={
                "products": [p.product_id for p in products], "dropped": compared.dropped,
                "lines": {pid: [line.model_dump() for line in lines] for pid, lines in compared.lines.items()}, **model_name(self.explain_llm)})
        for card, product in zip(cards, products):
            card.lines = compared.lines[card.product_id] or [kind_line(product)]
        self.shown, self.offered, self.phase = cards, [], "대화"
        words = [self._refused_kind() + FOUND[len(cards)], risk_order(products), ASK_WHICH.get(len(cards), "어느 상품이 궁금하세요?")]
        return self._reply(" ".join(word for word in words if word), cards=cards)

    def _refused_kind(self) -> str:
        """고객이 말한 종류가 투자성향 때문에 모두 빠졌으면 그렇다고 먼저 말한다."""
        kind = self.result.conditions.product_type if self.result.conditions else None
        of_kind = [p for p in self.products if p.product_type == kind]
        if not of_kind or any(is_suitable(self.customer.risk_type, p) for p in of_kind):
            return ""
        return (f"말씀하신 {kind} 상품은 고객님의 투자성향({self.customer.risk_type})보다 위험해서 권해 드릴 수 없어요. "
                "대신 성향에 맞는 ")

    # ---- 물음에 답하기 ----

    def _answer(self, text: str, on_step, number: int | None = None) -> list[Message]:
        """number는 고객이 말한 상품의 번호다."""
        products = [self._product(card.product_id) for card in self.shown]
        talk = [(m.role, " ".join([m.text, *(f"{n}번: {line.text}" for n, card in enumerate(m.cards, 1) for line in card.lines)])) for m in self.messages[:-1]]
        got = answer(text, products, risk_order(products), talk, TERMS, self.explain_llm)
        with self._telling(on_step):
            self.log.add(STEP_ANSWER, got.where, detail={"question": text, "dropped": got.dropped, "lines": [line.model_dump() for line in got.lines],
                                                         **model_name(self.explain_llm)})
        if got.where == "없음":
            about = f" ({self.shown[number - 1].name})" if number and len(self.shown) > 1 else ""   # 요약에는 번호가 없다
            self.to_ask = list(dict.fromkeys([*self.to_ask, text + about]))
            if self.summary is None or self.quiz:
                return self._reply(NOT_WRITTEN)
            self.summary = self.summary.model_copy(update={"to_ask": self.to_ask})   # 이미 준 요약에는 없으므로, 더한 것을 다시 준다
            return self._reply(NOT_WRITTEN, summary=self.summary)
        if got.where == "추천한 까닭":
            fits = [f"{n}번: {'. '.join(card.fits)}." for n, card in enumerate(self.shown, 1) if card.fits]
            return self._reply(" ".join([*fits, WHY_THESE]))
        fixed = {"답할 수 없음": CANNOT_ANSWER, "어느 상품인지 모름": WHICH_PRODUCT}.get(got.where) or (None if got.lines else NOT_CHECKED)
        if fixed:
            return self._reply(fixed)
        sources = {(line.source.label, line.source.text): line.source for line in got.lines}   # 같은 근거는 한 번만 보여 준다
        return self._reply(" ".join(line.text for line in got.lines), sources=list(sources.values()))

    # ---- 이해를 확인하고 정리하기 ----

    def _choose(self, card: Card, on_step=None) -> list[Message]:
        product, self.quiz = self._product(card.product_id), None   # 다른 상품을 두고 묻던 것은 그만둔다
        if product.principal_protected:
            return self._finish(card, on_step)
        self.quiz = make_quiz(product, self.cautions[card.product_id].loss, self.explain_llm)
        return self._reply(f"{BEFORE_CHOOSING} {self.quiz.question}", options=self.quiz.options)

    def _ask_again(self) -> list[Message]:
        return self._reply(f"{PICK_ONE} {self.quiz.question}", options=self.quiz.options)

    def _mark(self, choice: str, on_step) -> list[Message]:
        quiz, right = self.quiz, choice == self.quiz.answer
        with self._telling(on_step):
            self.log.add(STEP_QUIZ, "확인함" if right else "확인 못 함" if quiz.tries else "다시 설명함", detail={
                "product_id": quiz.product_id, "question": quiz.question, "answer": quiz.answer, "said": choice, "unsure": choice == UNSURE})
        if not right and not quiz.tries:
            self.quiz = once_more(quiz)
            return self._reply(f"{quiz.lesson} {ONCE_MORE} {quiz.question}", sources=[quiz.source], options=self.quiz.options)
        self.quiz = None
        card = next(card for card in self.shown if card.product_id == quiz.product_id)
        return self._finish(card, on_step, quiz, right)

    def _finish(self, card: Card, on_step, quiz: Quiz | None = None, right: bool = False) -> list[Message]:
        understood, note, lead, sources = None, None, "", []
        if quiz:
            understood, sources = "확인함" if right else "확인 못 함", [quiz.source]
            note = f"{quiz.topic} 알고 고르셨어요." if right else f"{quiz.topic} 아직 확인하지 못했어요. 판매사에서 설명을 다시 들으세요."
            lead = f"맞아요. {quiz.lesson} " if right else f"{quiz.lesson} "
        with self._telling(on_step):
            self.log.add(STEP_CHOICE, card.name, detail={"product_id": card.product_id, "understood": understood, "to_ask": self.to_ask})
            self.log.record_approval(True)
        self.summary = Summary(product_id=card.product_id, name=card.name, grade=card.grade, cautions=card.cautions, understood=understood, note=note, to_ask=self.to_ask)
        return self._reply(lead + SUMMED, sources=sources, summary=self.summary)
