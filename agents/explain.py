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
    "text는 금융을 잘 모르는 고객도 알아듣게 쉬운 말로, \"~합니다\"로 끝나는 한 문장으로 쓰세요. 숫자는 적힌 그대로 쓰세요.\n"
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
    "- 상품 정보: 물은 것의 답이 상품 정보에 있다. 수수료를 물으면 적혀 있는 총보수와 환매수수료가 답이다. 앞에서 이미 답한 것을 다시 물어도 상품 정보에서 찾아 답한다.\n"
    "- 낱말 풀이: 낱말의 뜻을 물었고, 바로 그 낱말이 낱말 풀이에 있다. 비슷한 다른 낱말만 있으면 답할 수 없음이다. 예금자보호가 되는지와 그 한도, 위험등급의 숫자가 크면 좋은지, 회사가 망하면 맡긴 돈이 어떻게 되는지, 낸 돈보다 더 물어내는지, 빌린 돈으로 넣어도 되는지, 돈을 어떻게 언제 찾는지, 세금을 얼마나 떼는지, 가입할 때 떼는 돈이 있는지, 투자설명서를 어디서 보는지를 물었을 때도 여기에 든다.\n"
    "- 추천한 까닭: 왜 이 상품을 추천했는지, 왜 자기에게 맞는지 묻는다. 상품 정보에 까닭이 적혀 있지 않아도 여기에 든다.\n"
    "- 없음: 담당자나 가입 방법처럼 상품에 대한 사실을 물었는데 상품 정보에 없다.\n"
    "- 답할 수 없음: 앞으로 오를지 내릴지, 어느 것을 사야 하는지, 당신이라면 무엇을 살지, 사기는 아닌지 믿어도 되는지, 금융의 원리나 시장 이야기처럼 상품 정보로 답할 것이 아니다.\n"
    "- 어느 상품인지 모름: 대화를 다시 읽어도 어느 상품을 묻는지 정말로 알 수 없다. 추천한 상품 모두에 대해 답할 수 있으면 고르지 마세요.\n"
    "where가 상품 정보나 낱말 풀이면 sentences에 답을 쓰고, 나머지면 sentences를 빈 목록으로 두세요.\n"
    "- 한 문장에는 상품 하나만 말하세요. 두 상품이 같아도 상품마다 한 문장씩 쓰세요. 어느 상품이 더 위험하거나 안전한지는 [위험등급 비교]를 보고 말하세요.\n"
    "- 자세히 알려 달라고 하면 4~7문장으로 쓰고, 손해를 볼 수 있는 경우를 가장 먼저 쓰세요. 다른 물음에는 한두 문장으로만 답하세요.\n"
    "- " + SENTENCE_RULES +
    "- 상품을 가리킬 때는 \"1번\"처럼 번호로 쓰세요. 어려운 낱말은 낱말 풀이를 보고 풀어 쓰세요.\n"
    "- product_number: 그 문장이 말하는 상품의 번호. 낱말 풀이를 근거로 쓴 문장이면 null\n"
    "- quote: 그 문장의 근거가 되는 구절을 상품 정보나 낱말 풀이에서 글자 그대로 베낀 것. 이어진 구절 하나만 베끼고, 떨어진 구절을 잇거나 가운데를 줄이지 마세요. 위험등급이나 총보수처럼 칸에 적힌 것이면 그 줄을 통째로, 어느 상품이 더 위험한지 말한 문장이면 [위험등급 비교]의 문장을 통째로 베끼세요.\n"
    "JSON으로만 답하세요."
)

# 상품을 가리키는 번호("1번은", "2번보다", "1번 상품"). 상품 정보의 숫자가 아니다. "한 달에 2번"처럼 횟수를 말한 것은 숫자로 센다
_NAMED = re.compile(r"(?<!\d)(\d{1,2})번(?=은|이(?!나|상)|과|와|도|의|을|보다| 상품)")
_ALONE = re.compile(r"(?<!\d)1번(?: 상품|(?=은|이(?!나|상)|과|와|도|의|을|보다|에|만|으로))")


def without_number(text: str) -> str:
    """상품 하나만 두고 답한 말에서 "1번"을 "이 상품"으로. 고객이 보는 1번은 추천한 상품이라 헷갈린다."""
    return _ALONE.sub("이 상품", text)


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
    where: Where | Literal["못 읽음", "일반 상식", "AI 의견"]   # 뒤의 둘은 agents/general.py와 agents/free.py가 답했을 때 부른 쪽이 적는다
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


ALWAYS = ("예금자보호", "투자위험등급", "펀드 재산", "펀드에서 돈 찾기", "펀드의 세금과 판매수수료", "투자설명서")   # 고객이 낱말을 말하지 않고 물어도("은행이 망해도 돌려받아?") 보여 주는 사실. AI가 기억하는 한도는 옛것일 수 있다


def terms_in(products: list[Product], terms: list[Term], said: str = "") -> list[Term]:
    """상품 글과 고객의 말(said)에 글자 그대로 나오는 낱말과, 늘 보여 주는 사실. 띄어쓰기는 보지 않는다."""
    text = "".join("".join(t.split()) for t in [*(p.description for p in products), said])
    return [term for term in terms if "".join(term.word.split()) in text or term.word in ALWAYS]


def shelf(products: list[Product]) -> str:
    return "\n\n".join(f"{n}번 상품\n{product_card(p)}" for n, p in enumerate(products, 1))


def _grades(said: _Pair, products: list[Product]) -> set[str] | None:
    """문장이 번호로 가리킨 상품들의 위험등급. 보여 주지 않은 번호를 말했으면 None."""
    named = {int(n) for n in _NAMED.findall(said.text)}
    if not named <= set(range(1, len(products) + 1)):
        return None
    return {str(products[n - 1].risk_grade) for n in named if products[n - 1].risk_grade is not None}


JOINED = " / "   # 근거가 여러 구절일 때 원문 사이에 넣는 표시
_JOINTS = (r"\n", r"\.{3}|…", r"(?<=[.?!])\s+", r"(?<=,)\s+")   # AI가 구절을 이어 붙이는 자리. 큰 것부터


def _grounds(quote: str, product: Product, joints: tuple[str, ...] = _JOINTS) -> list[str]:
    """근거의 원문. AI가 떨어진 구절을 이어 붙였으면 조각마다 찾는다. 하나라도 원문에 없으면 지어낸 것이 섞인 것이라 모두 버린다."""
    whole = source_of(quote.strip().removeprefix("설명:"), product)
    if whole or not joints:
        return [whole] if whole else []
    parts = [_grounds(part, product, joints[1:]) for part in re.split(joints[0], quote) if part.strip()]
    return [text for part in parts for text in part] if all(parts) else []


def _from_product(said: _Pair, product: Product, products: list[Product]) -> Source | None:
    texts, grades = list(dict.fromkeys(_grounds(said.quote, product))), _grades(said, products)
    if not texts or grades is None or check_claim(_NAMED.sub("", said.text), texts, product, grades, need_quote=False).problem:
        return None
    return Source(label="상품 설명" if quote_to_show(said.quote, product.description) else "상품 정보", text=JOINED.join(texts))


def _from_order(said: _Pair, order: str, products: list[Product]) -> Source | None:
    """어느 상품이 더 위험한지는 코드가 등급을 견줘 만든 말이라 그대로 근거가 된다."""
    same, grades = "".join(said.quote.removeprefix("[위험등급 비교]").split()).rstrip(".") == "".join(order.split()).rstrip("."), _grades(said, products)
    if not order or not same or grades is None or hanja_in(said.text) or not set(extract_numbers(_NAMED.sub("", said.text))) <= grades:
        return None
    return Source(label="위험등급 비교", text=order)


def _from_terms(said: _Pair, terms: list[Term]) -> Source | None:
    for term in terms:
        known = set(extract_numbers(term.meaning))
        if quote_to_show(said.quote, term.meaning) and set(extract_numbers(_NAMED.sub("", said.text))) <= known and not hanja_in(said.text):
            return Source(label=f"낱말 풀이: {term.word} ({term.source})", text=term.meaning)
    return None


def compare(products: list[Product], llm: LLM) -> Compared:
    """상품마다 무엇에 투자하고 언제 손해를 볼 수 있는지. 어느 쪽이 더 위험한지는 코드가 말한다(app/cards.py).

    설명 글로만 소개한다. 다른 칸까지 읽히면 상품마다 손해 이야기가 "최대 100%"로 같아진다.
    """
    products = [p.model_copy(update={"details": {}}) for p in products]
    lines: dict[str, list[Line]] = {p.product_id: [] for p in products}
    schema = create_model("Comparison", products=(list[_Introduced], Field(min_length=len(products), max_length=len(products))))
    try:
        told = llm.chat_json(COMPARE_SYSTEM_PROMPT, f"[상품 정보]\n{shelf(products)}", schema).products
    except LLMOutputError:
        return Compared(lines=lines, dropped=0)
    dropped, numbers = 0, [one.product_number for one in told]
    for one in told:   # 답한 순서가 아니라 답에 적힌 번호를 따른다. 없는 번호나 겹친 번호는 어느 상품의 말인지 알 수 없어 버린다
        known = 1 <= one.product_number <= len(products) and numbers.count(one.product_number) == 1
        for said in (one.invests, one.loses):
            if not said.text.strip():
                continue
            product = products[one.product_number - 1] if known else None
            source = _from_product(said, product, products) if product else None
            if source:
                lines[product.product_id].append(Line(text=said.text.strip(), source=source))
            else:
                dropped += 1
    return Compared(lines=lines, dropped=dropped)


def answer(question: str, products: list[Product], order: str, talk: list[tuple[str, str]], terms: list[Term], llm: LLM) -> Answer:
    """order는 위험등급을 견준 말(코드가 만든다), talk는 앞에서 나눈 말(누가, 무엇을)이다."""
    given = terms_in(products, terms)
    prompt = "\n\n".join([
        f"[상품 정보]\n{shelf(products)}",
        *([f"[위험등급 비교]\n{order}"] if order else []),
        "[낱말 풀이]\n" + ("\n".join(f"{t.word}: {t.meaning}" for t in given) or "없음"),
        "[앞에서 나눈 대화]\n" + ("\n".join(latest(talk)) or "없음"),
        f"[고객이 방금 한 말]\n{question}"])
    try:
        told = llm.chat_json(ANSWER_SYSTEM_PROMPT, prompt, _Answered)
    except LLMOutputError:
        return Answer(where="못 읽음")
    if told.where not in ("상품 정보", "낱말 풀이"):
        return Answer(where=told.where)
    lines = []
    for said in told.sentences:
        number = said.product_number or (1 if len(products) == 1 else 0)
        source = _from_product(said, products[number - 1], products) if 1 <= number <= len(products) else None
        if source and len(products) > 1:
            source.label = f"{number}번 {source.label}"
        source = source or _from_order(said, order, products) or _from_terms(said, given)
        if source and said.text.strip():
            lines.append(Line(text=said.text.strip(), source=source))
    return Answer(where=told.where, lines=lines, dropped=len(told.sentences) - len(lines))


def latest(talk: list[tuple[str, str]]) -> list[str]:
    kept, size = [], 0
    for who, text in reversed(talk):
        size += len(text)
        if size > TALK_LIMIT:
            break
        kept.append(f"{who}: {text}")
    return kept[::-1]
