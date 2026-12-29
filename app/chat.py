"""고객과 주고받는 상담 대화의 상태와 규칙. 화면(web/src)은 이것을 그리기만 한다.

추천하기까지는 docs/specs/2026-12-23-self-judging-chat-design.md, 추천한 뒤는 docs/specs/2026-12-24-after-recommendation-design.md를 따른다.
상품에 대한 AI의 말은 근거가 상품 정보에 있는 것만 Message에 담는다. 금융 상식과 의견은 그렇다고 표시한다. 이해 확인의 보기는 AI가 손해 문장을 줄인 말이라 숫자와 한자만 보고,
대신 원문을 함께 보여 준다. 그 밖의 말은 모두 여기에 정해 둔 글이다.
"""
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel

from agents.caution import Cautions, find_cautions
from agents.explain import JOINED, Answer, Source, answer, compare, without_number
from agents.extractor import extract_conditions
from agents.find_product import find_product
from agents.flow import consult, model_name
from agents.free import answer_freely
from agents.general import explain_general
from agents.llm import LLM, LLMOutputError
from agents.needs import missing_needs, wants_insurance
from agents.turn import Turn, read_turn
from agents.understanding import read_choice
from agents.web import Search, answer_from_web
from app.cards import Card, Summary, fit_points, grade_words, kind_line, risk_order
from app.quiz import UNSURE, Quiz, make_quiz, once_more
from core.catalog import PAST_RETURN
from core.decision_log import STEP_CAUTION, DecisionLog, LogEntry
from core.models import Conditions, ConsultResult, Customer, Product, RiskType
from rules.fact_check import extract_numbers
from rules.suitability import LOWEST_RISK_GRADE, is_suitable
from search.index import Retriever

STEP_COMPARE = "상품 견주기"
STEP_ANSWER = "질문에 답하기"
STEP_QUIZ = "이해 확인"
STEP_CHOICE = "고객 선택"


MAX_QUESTIONS = 2
QUESTIONS = {   # 물을 차례대로. 키는 Conditions의 칸
    "period_months": "기간은 어느 정도로 생각하시나요?",
    "amount_won": "금액은 어느 정도인가요?",
    "purpose": "어디에 사용할 자금인가요?",
}
REPLIES = {     # 물은 것마다 눌러서 답할 말
    "period_months": ["1년", "3년", "5년", "잘 모르겠습니다"],
    "amount_won": ["500만 원", "1천만 원", "3천만 원", "잘 모르겠습니다"],
    "purpose": ["노후 자금", "목돈 마련", "여유 자금", "잘 모르겠습니다"],
}
FIRST_WORDS = ["위험이 낮은 상품 추천", "퇴직금 3천만 원을 3년 동안 맡길 상품", "원금이 보장되는 상품 추천", "주식형 펀드 추천"]
SHOW_OR_NOT = ["네, 보여 주세요", "아니요, 괜찮습니다"]
GREETING = "안녕하세요. 핀세이프입니다. 어떤 상품을 찾으시나요? 금액과 기간을 알려 주시면 추천해 드립니다."
FOUND = {1: "다음 상품을 추천합니다.", 2: "다음 두 상품을 추천합니다.", 3: "다음 세 상품을 추천합니다.", 4: "다음 네 상품을 추천합니다."}
ASK_WHICH = {1: "궁금한 점은 바로 질문해 주세요.", 2: "어느 상품이 더 궁금하신가요?"}
AMONG = {2: "두", 3: "세", 4: "네"}
GUIDE = "금융상품에 대한 질문에만 답변할 수 있습니다. 찾는 상품이나 추천받은 상품에 대해 질문해 주세요."
TRY_AGAIN = "질문을 이해하지 못했습니다. 조금 다르게 말씀해 주세요."
NOTHING_SHOWN = "아직 추천한 상품이 없습니다. 찾으시는 상품을 먼저 알려 주세요."
WHICH_PRODUCT = "추천한 상품 가운데 몇 번 상품인지 알려 주세요."
WHICH_NAME = "어느 상품인지 이름을 조금 더 알려 주세요."
NO_SUCH_NAME = "말씀하신 이름의 상품은 찾지 못했습니다. 상품 이름을 조금 더 자세히 알려 주세요."
NOT_RECOMMENDED = "'{name}' 상품은 추천한 상품이 아닙니다. 자료에 있는 내용만 안내합니다."
TOO_RISKY = "'{name}' 상품은 고객님 투자성향({risk})보다 위험해서 추천할 수 없는 상품입니다. 궁금하신 내용만 안내합니다."
STILL_RISKY = "'{name}' 상품은 고객님 투자성향보다 위험해서 추천할 수 없습니다."
ABOUT_OTHER = "'{name}' 상품에 대한 답변입니다."   # 어느 상품의 자료를 읽었는지 늘 말한다. 이름을 잘못 들었으면 고객이 알아챈다
NO_GRADE = "'{name}' 상품은 위험등급 정보가 없어서 추천할 수 없는 상품입니다. 궁금하신 내용만 안내합니다."
ABOUT_CHOSEN = "'{name}' 상품에 대한 질문입니다."   # 이해 확인 중에 다른 상품을 물으면 "이 상품"이 둘이 된다
ONLY_SHOWN = "추천한 상품 가운데서만 선택할 수 있습니다. 몇 번으로 하실지 알려 주세요."
NO_THANKS = "알겠습니다. 조건을 바꿔 말씀해 주시면 다시 찾아보겠습니다."
NOT_WRITTEN = "상품 설명에 없는 내용입니다. 금융회사에 확인할 목록에 추가하겠습니다."
CANNOT_ANSWER = "답변하기 어려운 질문입니다. 상품 설명에 있는 내용만 안내할 수 있습니다."
NOT_CHECKED = "지금은 확인하지 못했습니다. 다시 질문해 주세요."   # 답을 읽지 못했거나 근거를 찾지 못했다. 정보에 없는 것과 다르다
GENERAL = "일반적인 금융 상식이며, 특정 상품의 정보는 아닙니다."
NOT_CONFIRMED = "지금 기준을 공공기관 글에서 확인하지 못했습니다. 정확한 기준은 국세청이나 금융감독원 같은 담당 기관에서 확인해 주세요."
OPINION = "AI의 의견입니다. 상품 설명을 함께 확인하세요."
NOT_PROMISED = "지난 수익률이며, 앞으로의 수익을 뜻하지 않습니다."   # 금융소비자보호법 제22조 제3항이 판매업자의 광고에 요구하는 내용
WHY_THESE = "조건에 맞는 상품 가운데 AI가 선정했습니다. 더 자세한 이유는 안내하기 어렵습니다."
BEFORE_CHOOSING = "선택하기 전에 한 가지만 확인하겠습니다."
ONCE_MORE = "상품 설명을 확인하고 다시 답해 주세요."
PICK_ONE = "보기 가운데 하나를 선택해 주세요."
SUMMED = "상담 내용을 정리했습니다. 핀세이프에서는 가입할 수 없습니다."


class NotOffered(ValueError):
    """지금 고를 수 있는 상품이 아니다."""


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
    other: str | None = None                 # 이름으로 묻고 있는, 추천하지 않은 상품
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
                 retriever: Retriever | None = None, search: Search | None = None):
        self.chat_id, self.created_at = str(uuid4()), datetime.now().astimezone().isoformat()
        self.customer = customer
        self.products = list(products)   # 새 상품은 이 대화에서만 더해진다
        self.added: list[Product] = []
        self.steps: dict[int, list[dict]] = {}   # 서버가 적는다. 몇 번째 말의 확인 과정인지
        self.llm, self.recommend_llm, self.judge_llm, self.explain_llm = llm, recommend_llm, judge_llm, explain_llm
        self.retriever = retriever       # 없으면 상품을 모두 후보로 넘긴다
        self.search = search             # 없으면 금융 상식을 AI가 아는 대로만 답한다
        self.messages: list[Message] = [Message(role="AI", text=GREETING)]
        self.phase: Literal["대화", "보여 줄까요"] = "대화"
        self.wishes: list[str] = []        # 원하는 것을 말한 고객의 말. 이어 붙여 조건을 읽는다
        self.asked: list[str] = []         # 이미 물은 칸
        self.shown: list[Card] = []        # 고객에게 보여 준 추천
        self.other: str | None = None      # 추천하지 않았는데 고객이 이름으로 묻고 있는 상품의 ID
        self.cautions: dict[str, Cautions] = {}   # 상품마다 찾아 둔 주의할 점. 상품 설명만 보고 정해져 다시 찾지 않는다
        self.quiz: Quiz | None = None      # 답을 기다리는 이해 확인 질문
        self.to_ask: list[str] = []        # 상품 정보에 없어서 금융회사에 물어볼 것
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
            raise NotOffered("지금 고를 수 있는 상품이 아닙니다")

        def press() -> list[Message]:
            self.messages.append(Message(role="고객", text=f"{number}번 상품 선택"))
            return [self.messages[-1], *self._choose(self.shown[number - 1])]
        return self._or_undo(press)

    def suggestions(self) -> list[str]:
        """입력 칸 위에 버튼으로 둘 말."""
        if self.customer.risk_type is None or self.quiz:   # 이해 확인의 보기는 말풍선 안에 있다
            return []
        if self.phase == "보여 줄까요":
            return SHOW_OR_NOT
        field = next((f for f, question in QUESTIONS.items() if question == self._last_words((GENERAL, OPINION))), None)
        if field:
            return REPLIES[field]
        if self.shown:
            compare_all = [f"{AMONG[len(self.shown)]} 상품의 위험등급 비교"] if len(self.shown) > 1 else []
            return ["1번 상품 자세히 설명", *compare_all, "총보수와 환매수수료는 얼마인가요?", "더 안전한 상품으로 다시 추천"]   # 짧은 것 둘을 앞에 두면 휴대폰에서 한 줄에 들어간다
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

    def _last_words(self, besides: tuple[str, ...] = (GENERAL,)) -> str:
        """AI가 마지막으로 한 말. 상식을 끼워 물어도 하던 상담을 잇도록 상식으로 답한 말은 건너뛴다. 의견은 "그걸로 할게요"가 가리킬 수 있어 남긴다."""
        return next(m.text for m in reversed(self.messages) if m.role == "AI" and not m.text.endswith(besides))

    def _product(self, product_id: str) -> Product:
        return next(p for p in self.products if p.product_id == product_id)

    def _hear(self, text: str, on_step) -> list[Message]:
        last = self._last_words()
        self.messages.append(Message(role="고객", text=text))
        if self.customer.risk_type is None:
            return self._recommend(text, Conditions(), on_step)
        if self.quiz and text in self.quiz.options:   # 버튼을 눌렀다
            return self._mark(text, on_step)
        if text == UNSURE and last in QUESTIONS.values():   # 되물은 말의 버튼이다. 뜻이 정해져 있어 모델에 묻지 않는다
            turn = Turn(kind="그냥 추천")
        else:
            turn = read_turn(text, last, [card.name for card in self.shown], self.llm, other=self._other_name())
        if self.quiz:
            asked = [card.product_id for card in self.shown].index(self.quiz.product_id) + 1
            other = turn.kind == "고름" and turn.product_number not in (None, asked)   # "2번으로 할게요"의 번호를 보기로 읽지 않게 먼저 본다
            choice = None if other else read_choice(text, self.quiz.question, self.quiz.options, self.explain_llm)
            if choice is not None:
                return self._mark(self.quiz.options[choice], on_step)
            # 보기를 고른 말이 아니다. 틀린 것으로 세지 않고 그 말을 들어준다
            if turn.kind == "상품 질문":
                return [*self._about(text, turn, on_step), *self._ask_again(name_it=self.other is not None)]
            if turn.kind in ("그 밖", "좋아요", "그냥 추천") or turn.kind == "고름" and not other:
                return self._ask_again()
            self.quiz = None
        if self.phase == "보여 줄까요" and turn.kind in ("좋아요", "그냥 추천"):
            return self._show(self.offered, on_step)
        if (turn.kind == "싫어요" or turn.kind == "고름" and not self.shown) and self._new_wish(text):   # "아니요, 1년만 할게요"나 "그럼 채권형으로 해 주세요"처럼 새로 바라는 것을 말한다
            turn.kind = "원하는 것"
        if turn.kind == "싫어요":
            self.phase, self.offered = "대화", []
            return self._reply(NO_THANKS)
        if turn.kind == "그 밖" or turn.kind == "좋아요":
            return self._free(text, on_step, note="") or self._reply(GUIDE)
        if turn.kind == "상품 질문":
            return self._about(text, turn, on_step)
        if turn.kind == "고름":
            if not self.shown:
                return self._reply(NOTHING_SHOWN)
            return self._pick(text, turn, on_step)
        return self._wish(text, turn.kind == "그냥 추천" and bool(self.asked), on_step)   # 묻기도 전에 "하나 추천해 줘"라고 한 것은 그냥 추천이 아니다

    def _pick(self, text: str, turn: Turn, on_step) -> list[Message]:
        """추천한 상품만 고를 수 있다. 이름을 말했으면 번호보다 이름을 먼저 본다."""
        number = turn.product_number
        if turn.product_name:
            found = self._find(turn.product_name)
            if found is None:
                return self._reply(TRY_AGAIN)
            if found:
                number = self._shown_number(found[0]) if len(found) == 1 else None
                if number is None:
                    return self._reply(ONLY_SHOWN)
            elif number is None:   # "예금으로 할래요"처럼 종류를 말한 것이면 원하는 것이다
                return self._wish(text, False, on_step)
        elif number is None and self.other:   # "그걸로 할게요"의 그것이 방금 물은 다른 상품일 수 있다
            return self._reply(ONLY_SHOWN)
        if number is None and len(self.shown) == 1:
            number = 1
        return self._reply(WHICH_PRODUCT) if number is None else self._choose(self.shown[number - 1], on_step)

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
                self.phase, self.offered = "대화", []   # 앞서 보여 줄지 물은 것은 그만둔다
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
        self.shown, self.other, self.offered, self.to_ask, self.summary, self.phase = [], None, [], [], None, "대화"
        if result.status != "추천":
            return self._reply(result.message)
        cards = [self._card(product_id) for product_id in result.picked]
        # 꼭 원하는 것을 채우는 상품부터, 같으면 위험한 것부터
        cards.sort(key=lambda card: (sum(need.answer != "맞음" for need in card.needs), self._product(card.product_id).risk_grade or LOWEST_RISK_GRADE + 1))
        missing = missing_needs(result)
        if missing:
            self.offered, self.phase = cards, "보여 줄까요"
            names = ", ".join(f"'{need}'" for need in missing)
            return self._reply(f"{names} 조건에 맞는 상품은 찾지 못했습니다. 조건에 맞지 않는 상품이라도 보여 드릴까요?")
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
        self.shown, self.other, self.offered, self.phase = cards, None, [], "대화"
        words = [self._refused_kind() + FOUND[len(cards)], risk_order(products), ASK_WHICH.get(len(cards), "어느 상품이 더 궁금하신가요?")]
        return self._reply(" ".join(word for word in words if word), cards=cards)

    def _refused_kind(self) -> str:
        """고객이 말한 종류가 투자성향 때문에 모두 빠졌으면 그렇다고 먼저 말한다."""
        kind = self.result.conditions.product_type if self.result.conditions else None
        of_kind = [p for p in self.products if p.product_type == kind]
        if not of_kind or any(is_suitable(self.customer.risk_type, p) for p in of_kind):
            return ""
        return (f"{kind} 상품은 고객님 투자성향({self.customer.risk_type})보다 위험해서 추천할 수 없습니다. 대신 ")

    # ---- 물음에 답하기 ----

    def _find(self, name: str) -> list[Product] | None:
        """이름으로 말한 상품. 없으면 빈 목록, 모델의 답을 못 읽었으면 None. 같은 펀드라면 추천한 상품이 먼저다."""
        shown = {card.product_id for card in self.shown}
        try:
            return find_product(name, sorted(self.products, key=lambda p: p.product_id not in shown), self.llm)
        except LLMOutputError:
            return None

    def _shown_number(self, product: Product) -> int | None:
        return next((n for n, card in enumerate(self.shown, 1) if card.product_id == product.product_id), None)

    def _other_name(self) -> str | None:
        """이름으로 묻고 있는 상품. 상품 목록을 바꿔 켜면 저장된 상담의 상품이 없을 수 있다."""
        product = next((p for p in self.products if p.product_id == self.other), None)
        if product is None:
            self.other = None
        return product.product_name if product else None

    def _with_question(self, text: str) -> str:
        """어느 상품인지 되물은 뒤에 이름만 말했으면, 처음에 물은 말을 앞에 잇는다."""
        if len(self.messages) > 2 and self.messages[-2].text.startswith((WHICH_NAME, NO_SUCH_NAME)):
            return f"{self.messages[-3].text} {text}"
        return text

    def _about(self, text: str, turn: Turn, on_step) -> list[Message]:
        """고객이 물은 상품을 정하고, 그 상품의 자료를 읽고 답한다."""
        number = turn.product_number
        if turn.product_name:
            found = self._find(turn.product_name)
            if found is None:
                return self._reply(NOT_CHECKED)
            if not found:   # "모자형 펀드"처럼 낱말을 상품 이름으로 들었을 수 있다
                return self._general(text, on_step) or self._free(text, on_step) or self._reply(NO_SUCH_NAME)
            if len(found) != 1:
                return self._reply(" ".join([WHICH_NAME, ", ".join(f"'{p.product_name}'" for p in found)]))
            number, text = self._shown_number(found[0]), self._with_question(text)
            if number is None:
                return self._answer_other(text, found[0], on_step)
        self.other = None
        return self._answer(text, on_step, number) if self.shown else self._general(text, on_step) or self._free(text, on_step) or self._reply(NOTHING_SHOWN)

    def _general(self, text: str, on_step, unfound: bool = True) -> list[Message] | None:
        """상품 자료로 답할 수 없는 금융 상식. AI도 모르면 None이고, 부른 쪽이 모른다고 답한다. unfound: 한도나 세율을 찾지 못했을 때 그렇다고 말한다."""
        found = answer_from_web(text, self.search, self.explain_llm) if self.search else None
        if found == []:   # 찾아봐야 하는 한도나 세율인데 근거가 없다. AI가 기억하는 숫자는 옛것일 수 있고, 고객이 말한 숫자를 맞다고 할 수도 있어 의견으로도 답하지 않는다
            return self._reply(NOT_CONFIRMED) if unfound else None
        if found:
            got = Answer(where="공공기관 글", lines=found)
            self._note_answer(text, got, on_step)
            return self._reply(f"{self._words(got)} {GENERAL}", sources=self._sources(got))
        known = explain_general(text, self.explain_llm)
        if known is None:
            return None
        self._note_answer(text, Answer(where="일반 상식"), on_step, said=known)
        return self._reply(f"{known} {GENERAL}")

    def _free(self, text: str, on_step, note: str = OPINION) -> list[Message] | None:
        """정해진 거절 문장 대신 AI가 자료와 앞 대화를 보고 답한다. 거짓말을 걸러 남는 말이 없으면 None이고, 부른 쪽이 정해진 문장으로 답한다."""
        products = [self._product(card.product_id) for card in self.shown]
        said = answer_freely(text, products, risk_order(products) if products else "", self._talk(self.messages[:-1]), self.customer.risk_type, self.explain_llm)
        if said is None:
            return None
        self._note_answer(text, Answer(where="AI 의견"), on_step, said=said)
        return self._reply(f"{said} {note}".strip())

    @staticmethod
    def _talk(messages: list[Message]) -> list[tuple[str, str]]:
        """모델에게 보여 줄 앞 대화. 카드에 적은 소개도 함께 넣는다."""
        return [(m.role, " ".join([m.text, *(f"{n}번: {line.text}" for n, card in enumerate(m.cards, 1) for line in card.lines)])) for m in messages]

    def _answer_other(self, text: str, product: Product, on_step) -> list[Message]:
        """추천하지 않은 상품. 그 상품의 자료만 읽고 답하며, 추천이 아니라는 것을 먼저 말한다."""
        before, first = self.other, self.other != product.product_id
        self.other = product.product_id
        risky = not is_suitable(self.customer.risk_type, product) and product.risk_grade is not None
        words = TOO_RISKY if risky else NOT_RECOMMENDED if is_suitable(self.customer.risk_type, product) else NO_GRADE
        words = words if first else STILL_RISKY if risky else ABOUT_OTHER
        opening = words.format(name=product.product_name, risk=self.customer.risk_type) + " "
        known = " 고객의 투자성향보다 위험해서 추천할 수 없다." if risky else ""
        got = answer(f"{text}\n(고객이 묻는 상품은 1번 상품이다. 추천한 상품이 아니다.{known} 고객에게 맞는지, 사도 되는지 물으면 \"답할 수 없음\"을 고른다)",
                     [product], "", [], self.explain_llm)
        self._note_answer(text, got, on_step, product_id=product.product_id)
        if got.where == "금융 상식":   # "변액보험이 어떤 보험이에요?"처럼 낱말을 상품 이름으로 들었다. 묻고 있는 상품으로 남기지 않는다
            self.other = before
            return self._general(text, on_step) or self._free(text, on_step) or self._reply(NOT_CHECKED)
        if got.where == "없음":
            return self._not_written(f"{text} ({product.product_name})", opening)
        if not got.lines:
            return self._reply(opening + (CANNOT_ANSWER if got.where in ("답할 수 없음", "추천한 까닭") else NOT_CHECKED))
        return self._reply(opening + without_number(self._words(got)), sources=self._sources(got))

    def _not_written(self, asked: str, opening: str = "") -> list[Message]:
        """자료에 없는 물음은 금융회사에 물어볼 목록에 적는다. 이미 준 요약에는 없으므로, 더한 것을 다시 준다."""
        self.to_ask = list(dict.fromkeys([*self.to_ask, asked]))
        if self.summary is None or self.quiz:
            return self._reply(opening + NOT_WRITTEN)
        self.summary = self.summary.model_copy(update={"to_ask": self.to_ask})
        return self._reply(opening + NOT_WRITTEN, summary=self.summary)

    def _note_answer(self, text: str, got: Answer, on_step, **more) -> None:
        if self.log is None:   # 아직 추천한 적이 없다. 판단 기록은 추천부터 적는다
            return
        with self._telling(on_step):
            self.log.add(STEP_ANSWER, got.where, detail={"question": text, "dropped": got.dropped, "lines": [line.model_dump() for line in got.lines],
                                                         **more, **model_name(self.explain_llm)})

    def _words(self, got: Answer) -> str:
        past = any(part.startswith(PAST_RETURN) and extract_numbers(part) for line in got.lines for part in line.source.text.split(JOINED))
        return " ".join([*(line.text for line in got.lines), *([NOT_PROMISED] if past else [])])

    def _sources(self, got: Answer) -> list[Source]:
        """같은 근거는 한 번만 보여 준다. 인터넷의 같은 글에서 긴 구절이 짧은 구절을 품고 있으면 긴 것만 보여 준다."""
        shown = list({(line.source.label, line.source.text): line.source for line in got.lines}.values())
        return [s for s in shown if not s.url or not any(s is not other and s.url == other.url and s.text in other.text for other in shown)]

    def _answer(self, text: str, on_step, number: int | None = None) -> list[Message]:
        """추천한 상품에 대한 물음. number는 고객이 말한 상품의 번호다. 견주는 물음에도 답하도록 추천한 상품을 모두 읽는다."""
        products, said = [self._product(card.product_id) for card in self.shown], self.messages[:-1]
        said = [m for n, m in enumerate(said) if not any(near.text.endswith((GENERAL, OPINION)) for near in said[n:n + 2])]   # 상식과 의견을 묻고 답한 것은 뺀다. 남겨 두면 AI가 그 말을 상품 자료처럼 근거로 댄다
        got = answer(text, products, risk_order(products), self._talk(said), self.explain_llm)
        self._note_answer(text, got, on_step)
        if got.where in ("없음", "금융 상식", "답할 수 없음") and number is None:   # 상품 자료로 답했는데 근거가 없는 것은 여기에 오지 않는다. 상식으로 메우면 안 된다
            general = self._general(text, on_step, unfound=got.where != "없음")   # 자료에 없는 상품의 사실은 금융회사에 물어볼 목록에 적는다
            if general:
                return general
        if got.where == "없음":
            about = f" ({self.shown[number - 1].name})" if number and len(self.shown) > 1 else ""   # 요약에는 번호가 없다
            return self._not_written(text + about)
        if got.where == "추천한 까닭":
            opinion = len(self.messages) > 1 and self.messages[-2].text.endswith(OPINION)   # 의견 바로 뒤의 "왜요?"는 그 의견의 까닭을 묻는다
            because = self._free(text, on_step) if opinion else None
            if because:
                return because
            fits = [f"{n}번: {'. '.join(card.fits)}." for n, card in enumerate(self.shown, 1) if card.fits]
            return self._reply(" ".join([*fits, WHY_THESE]))
        fixed = {"답할 수 없음": CANNOT_ANSWER, "어느 상품인지 모름": WHICH_PRODUCT}.get(got.where) or (None if got.lines else NOT_CHECKED)
        if fixed:
            return (self._free(text, on_step) if fixed != WHICH_PRODUCT else None) or self._reply(fixed)
        return self._reply(self._words(got), sources=self._sources(got))

    # ---- 이해를 확인하고 정리하기 ----

    def _choose(self, card: Card, on_step=None) -> list[Message]:
        product, self.quiz, self.other = self._product(card.product_id), None, None   # 다른 상품을 두고 묻던 것은 그만둔다
        if product.principal_protected:
            return self._finish(card, on_step)
        self.quiz = make_quiz(product, self.cautions[card.product_id].loss, self.explain_llm)
        return self._reply(f"{BEFORE_CHOOSING} {self.quiz.question}", options=self.quiz.options)

    def _ask_again(self, name_it: bool = False) -> list[Message]:
        whose = ABOUT_CHOSEN.format(name=self._product(self.quiz.product_id).product_name) + " " if name_it else ""
        return self._reply(f"{whose}{PICK_ONE} {self.quiz.question}", options=self.quiz.options)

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
            note = f"{quiz.topic} 확인했습니다." if right else f"{quiz.topic} 아직 확인하지 못했습니다. 가입하기 전에 금융회사에서 설명을 다시 들으세요."
            lead = f"맞습니다. {quiz.lesson} " if right else f"{quiz.lesson} "
        with self._telling(on_step):
            self.log.add(STEP_CHOICE, card.name, detail={"product_id": card.product_id, "understood": understood, "to_ask": self.to_ask})
            self.log.record_approval(True)
        self.summary = Summary(product_id=card.product_id, name=card.name, grade=card.grade, cautions=card.cautions, understood=understood, note=note, to_ask=self.to_ask)
        return self._reply(lead + SUMMED, sources=sources, summary=self.summary)
