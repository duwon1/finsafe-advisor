"""고객이 상품에 꼭 있어야 한다고 말한 것을 뽑는다. 다섯 조건(목적, 기간, 금액, 종류, 위험 선호)에 없는 요구를 다룬다."""
from pydantic import BaseModel, Field, create_model

from agents.llm import LLM, LLMOutputError
from agents.product_info import product_card, source_of
from core.models import ConsultResult, NeedAnswer, NeedCheck, Product

MAX_NEEDS = 3

NEEDS_SYSTEM_PROMPT = (
    "당신은 고객이 한 말에서, 상품이 꼭 갖추어야 한다고 고객이 직접 말한 점을 뽑는 도구입니다.\n"
    "- \"~되는 걸로\", \"~없는 걸로\", \"~이면 안 돼요\"처럼 상품을 고르는 조건으로 말한 것만 뽑으세요.\n"
    "- 예금이나 적금을 들고 싶다고 했으면 \"예금\"이나 \"적금\"이라고 뽑으세요. 가진 돈이 예금에서 나왔다거나, 예금과 견주거나, 예금은 싫다고 한 말은 아닙니다.\n"
    "- 투자 목적, 기간, 금액, 펀드와 보험의 종류는 뽑지 마세요. 따로 다룹니다.\n"
    "- 안전하게, 수익이 높게처럼 정도를 말한 바람도 뽑지 마세요.\n"
    "- 하나를 열 글자 안팎의 짧은 말로 쓰고, 중요한 순서로 세 개까지만 쓰세요. 없으면 빈 목록으로 두세요. 짐작하지 마세요.\n"
    "JSON으로만 답하세요."
)


class _Needs(BaseModel):
    needs: list[str]


def extract_needs(question: str, llm: LLM) -> list[str]:
    try:
        found = llm.chat_json(NEEDS_SYSTEM_PROMPT, f"고객이 한 말: {question}", _Needs).needs
    except LLMOutputError:   # 요구를 못 읽어도 추천은 할 수 있다
        return []
    return list(dict.fromkeys(need.strip() for need in found if need.strip()))[:MAX_NEEDS]


def missing_needs(result: ConsultResult) -> list[str]:
    """추천한 상품 가운데 맞는 것이 하나도 없는 요구."""
    shown = {rec.product_id for rec in result.recommendations} | set(result.picked)
    met = {check.need for check in result.need_checks if check.answer == "맞음" and check.product_id in shown}
    return [need for need in result.needs if need not in met]


CHECK_NEEDS_SYSTEM_PROMPT = (
    "당신은 고객이 꼭 원하는 것을 상품이 채우는지 상품 정보만 보고 가리는 도구입니다. "
    "상품 정보에 적힌 것만 사실입니다. 다른 지식이나 짐작은 쓰지 마세요.\n"
    "번호마다 needs에 차례로 쓰세요. quote에는 가장 관련 있는 구절을 상품 정보에서 그대로 베끼고, answer에는 상품이 그것을 채우면 \"맞음\", "
    "채우지 못하면 \"안 맞음\", 알 수 없으면 \"정보에 없음\"을 쓰세요.\n"
    "JSON으로만 답하세요."
)


class NeedReply(BaseModel):
    quote: str
    answer: NeedAnswer


def read_replies(product: Product, needs: list[str], replies: list[NeedReply] | None) -> list[NeedCheck]:
    if replies is None:
        return [NeedCheck(product_id=product.product_id, need=need, answer="정보에 없음") for need in needs]
    result = []
    for need, given in zip(needs, replies):
        quote = source_of(given.quote, product)
        answer = "정보에 없음" if given.answer == "맞음" and quote is None else given.answer   # 근거 없는 "맞음"은 믿지 않는다
        result.append(NeedCheck(product_id=product.product_id, need=need, answer=answer, quote=quote))
    return result


def check_needs(product: Product, needs: list[str], llm: LLM) -> list[NeedCheck]:
    prompt = "\n".join(["[상품 정보]", product_card(product), "", f"[고객이 꼭 원하는 것 {len(needs)}개]", *(f"{n}. {need}" for n, need in enumerate(needs, 1))])
    schema = create_model("NeedReplies", needs=(list[NeedReply], Field(min_length=len(needs), max_length=len(needs))))
    try:
        return read_replies(product, needs, llm.chat_json(CHECK_NEEDS_SYSTEM_PROMPT, prompt, schema).needs)
    except LLMOutputError:
        return read_replies(product, needs, None)


INSURANCE_SYSTEM_PROMPT = (
    "당신은 고객이 보험 상품을 찾는지 가리는 도구입니다.\n"
    "고객이 보험 상품을 찾거나 함께 보고 싶어 하면 wants_insurance에 true, 아니면 false를 쓰세요.\n"
    "JSON으로만 답하세요."
)


class _Insurance(BaseModel):
    wants_insurance: bool


def wants_insurance(question: str, llm: LLM) -> bool:
    try:
        return llm.chat_json(INSURANCE_SYSTEM_PROMPT, f"고객이 한 말: {question}", _Insurance).wants_insurance
    except LLMOutputError:
        return False
