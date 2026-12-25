"""추천한 상품을 견주어 소개하고, 앞 대화를 이어 물음에 답한다(설계 docs/specs/2026-12-24-after-recommendation-design.md).

AI가 상품 글을 직접 읽고 말한다. 코드는 문장마다 근거 구절이 상품 정보나 낱말 풀이에 글자 그대로 있는지, 숫자가 거기 있는 것인지만 보고,
근거가 없는 문장은 빼고 내보낸다. 구절은 진짜인데 말의 뜻이 다르면 막지 못한다. 그래서 근거 원문을 함께 보여 준다.
"""
import re
from typing import Literal

from pydantic import BaseModel, Field, create_model

from agents.llm import LLM, LLMOutputError
from agents.product_info import product_card, source_of
from core.models import Product, Term
from rules.fact_check import check_claim, extract_numbers, hanja_in, quote_to_show

TALK_LIMIT = 3000   # 지시문에 넣는 앞 대화의 글자 수. 상품 글과 합쳐 모델이 한 번에 읽는 길이를 넘지 않게 한다

NEVER_INVENT = (
    "절대 지어내지 마세요. 틀린 설명을 들은 고객은 돈을 잃을 수 있습니다. "
    "아래 {given}에 있는 것만 말하세요. 짐작하지 말고, 비슷한 것을 대신 말하지 마세요.\n"
)
SENTENCE_RULES = (
    "text는 금융을 잘 모르는 고객도 알아듣게 쉬운 해요체 한 문장으로 쓰세요. 숫자는 적힌 그대로 쓰세요.\n"
)

COMPARE_SYSTEM_PROMPT = (
    "당신은 고객에게 추천한 상품들을 짧게 소개하는 금융상품 상담원입니다.\n"
    + NEVER_INVENT.format(given="상품 정보") +
    "상품마다 products에 번호 차례로 쓰세요.\n"
    "- invests: 무엇에 투자하는 상품인지, 투자하지 않는 상품이면 무엇을 주는 상품인지\n"
    "- loses: 어떤 때 손해를 볼 수 있는지. 상품 정보에 그런 말이 없으면 text와 quote를 빈 글로 두세요.\n"
    + SENTENCE_RULES +
    "수익이 얼마나 나는지는 말하지 마세요.\n"
    "quote에는 그 문장의 근거가 되는 구절을 상품 정보의 설명에서 글자 그대로 베끼세요.\n"
    "JSON으로만 답하세요."
)

ANSWER_SYSTEM_PROMPT = (
    "당신은 금융상품 상담원입니다. 추천받은 상품에 대해 고객이 묻습니다. 앞에서 나눈 대화를 이어서 답하세요.\n"
    + NEVER_INVENT.format(given="상품 정보와 낱말 풀이") +
    "먼저 where에 답이 어디에 있는지 고르세요.\n"
    "- 상품 정보: 물은 것의 답이 상품 정보에 있다.\n"
    "- 낱말 풀이: 낱말의 뜻을 물었고, 그 낱말이 낱말 풀이에 있다.\n"
    "- 추천한 까닭: 왜 이 상품을 추천했는지, 왜 자기에게 맞는지 묻는다.\n"
    "- 없음: 수수료나 가입 방법처럼 상품에 대한 사실을 물었는데 상품 정보에 없다.\n"
    "- 답할 수 없음: 앞으로 오를지 내릴지, 어느 것을 사야 하는지, 금융의 원리나 시장 이야기처럼 상품 정보로 답할 것이 아니다.\n"
    "- 어느 상품인지 모름: 대화를 다시 읽어도 어느 상품을 묻는지 정말로 알 수 없다. 추천한 상품 모두에 대해 답할 수 있으면 고르지 마세요.\n"
    "where가 상품 정보나 낱말 풀이면 sentences에 답을 쓰고, 나머지면 sentences를 빈 목록으로 두세요.\n"
    "- 자세히 알려 달라고 하면 4~7문장으로 쓰고, 손해를 볼 수 있는 경우를 가장 먼저 쓰세요. 다른 물음에는 한두 문장으로만 답하세요.\n"
    "- " + SENTENCE_RULES +
    "- 상품을 가리킬 때는 \"1번\"처럼 번호로 쓰세요. 어려운 낱말은 낱말 풀이를 보고 풀어 쓰세요.\n"
    "- product_number: 그 문장이 말하는 상품의 번호. 낱말 풀이를 근거로 쓴 문장이면 null\n"
    "- quote: 그 문장의 근거가 되는 구절을 상품 정보나 낱말 풀이에서 글자 그대로 베낀 것. 위험등급이나 총보수처럼 칸에 적힌 것이면 그 줄을 통째로 베끼세요.\n"
    "JSON으로만 답하세요."
)

_NUMBERED = re.compile(r"(?<!\d)[1-4]번")   # 상품을 가리키는 번호. 상품 정보의 숫자가 아니다

Where = Literal["상품 정보", "낱말 풀이", "추천한 까닭", "없음", "답할 수 없음", "어느 상품인지 모름"]


class Source(BaseModel):
    label: str   # 어디에 적힌 글인지
    text: str


class Line(BaseModel):
    """고객에게 나가는 문장 하나와 그 근거."""
    text: str
    source: Source


class Compared(BaseModel):
    lines: dict[str, list[Line]]   # 상품 ID마다
    dropped: int                   # 근거를 찾지 못해 뺀 문장 수


class Answer(BaseModel):
    where: Where | Literal["못 읽음"]
    lines: list[Line] = []
    dropped: int = 0


class _Pair(BaseModel):
    text: str
    quote: str


class _Said(_Pair):
    product_number: int | None


class _Introduced(BaseModel):   # 한꺼번에 쓰게 하면 손해 이야기를 빠뜨린다. 물을 것을 칸으로 정해 둔다
    product_number: int
    invests: _Pair
    loses: _Pair


class _Answered(BaseModel):
    where: Where
    sentences: list[_Said]


def terms_in(products: list[Product], terms: list[Term]) -> list[Term]:
    """상품 글에 글자 그대로 나오는 낱말만. 띄어쓰기는 보지 않는다."""
    text = "".join("".join(p.description.split()) for p in products)
    return [term for term in terms if "".join(term.word.split()) in text]


def _shelf(products: list[Product]) -> str:
    return "\n\n".join(f"{n}번 상품\n{product_card(p)}" for n, p in enumerate(products, 1))


def _from_product(said: _Pair, product: Product, grades: set[str]) -> Source | None:
    text = source_of(said.quote, product)
    if text is None or check_claim(_NUMBERED.sub("", said.text), [said.quote], product, grades, need_quote=False).problem:
        return None
    return Source(label="상품 설명" if quote_to_show(said.quote, product.description) else "상품 정보", text=text)


def _from_terms(said: _Pair, terms: list[Term]) -> Source | None:
    for term in terms:
        known = set(extract_numbers(term.meaning))
        if quote_to_show(said.quote, term.meaning) and set(extract_numbers(_NUMBERED.sub("", said.text))) <= known and not hanja_in(said.text):
            return Source(label=f"낱말 풀이: {term.word} ({term.source})", text=term.meaning)
    return None


def compare(products: list[Product], llm: LLM) -> Compared:
    """상품마다 무엇에 투자하고 언제 손해를 볼 수 있는지. 어느 쪽이 더 위험한지는 코드가 말한다(app/cards.py)."""
    lines: dict[str, list[Line]] = {p.product_id: [] for p in products}
    schema = create_model("Comparison", products=(list[_Introduced], Field(min_length=len(products), max_length=len(products))))
    try:
        told = llm.chat_json(COMPARE_SYSTEM_PROMPT, f"[상품 정보]\n{_shelf(products)}", schema).products
    except LLMOutputError:
        return Compared(lines=lines, dropped=0)
    dropped, grades = 0, _grades(products)
    for product, one in zip(products, told):
        for said in (one.invests, one.loses):
            if not said.text.strip():
                continue
            source = _from_product(said, product, grades)
            if source:
                lines[product.product_id].append(Line(text=said.text.strip(), source=source))
            else:
                dropped += 1
    return Compared(lines=lines, dropped=dropped)


def answer(question: str, products: list[Product], order: str, talk: list[tuple[str, str]], terms: list[Term], llm: LLM) -> Answer:
    """order는 위험등급을 견준 말(코드가 만든다), talk는 앞에서 나눈 말(누가, 무엇을)이다."""
    given = terms_in(products, terms)
    prompt = "\n\n".join([
        f"[상품 정보]\n{_shelf(products)}",
        *([f"[위험등급 비교]\n{order}"] if order else []),
        "[낱말 풀이]\n" + ("\n".join(f"{t.word}: {t.meaning}" for t in given) or "없음"),
        "[앞에서 나눈 대화]\n" + ("\n".join(_latest(talk)) or "없음"),
        f"[고객이 방금 한 말]\n{question}"])
    try:
        told = llm.chat_json(ANSWER_SYSTEM_PROMPT, prompt, _Answered)
    except LLMOutputError:
        return Answer(where="못 읽음")
    if told.where not in ("상품 정보", "낱말 풀이"):
        return Answer(where=told.where)
    lines, grades = [], _grades(products)
    for said in told.sentences:
        number = said.product_number or (1 if len(products) == 1 else 0)
        source = _from_product(said, products[number - 1], grades) if 1 <= number <= len(products) else None
        if source and len(products) > 1:
            source.label = f"{number}번 {source.label}"
        source = source or _from_terms(said, given)
        if source and said.text.strip():
            lines.append(Line(text=said.text.strip(), source=source))
    return Answer(where=told.where, lines=lines, dropped=len(told.sentences) - len(lines))


def _grades(products: list[Product]) -> set[str]:
    return {str(p.risk_grade) for p in products if p.risk_grade is not None}


def _latest(talk: list[tuple[str, str]]) -> list[str]:
    kept, size = [], 0
    for who, text in reversed(talk):
        size += len(text)
        if size > TALK_LIMIT:
            break
        kept.append(f"{who}: {text}")
    return kept[::-1]
