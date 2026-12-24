"""고객이 상품에 꼭 있어야 한다고 말한 것을 뽑는다. 다섯 조건(목적, 기간, 금액, 종류, 위험 선호)에 없는 요구를 다룬다."""
from pydantic import BaseModel

from agents.llm import LLM, LLMOutputError
from core.models import ConsultResult

MAX_NEEDS = 3

NEEDS_SYSTEM_PROMPT = (
    "당신은 고객이 한 말에서, 상품이 꼭 갖추어야 한다고 고객이 직접 말한 점을 뽑는 도구입니다.\n"
    "- \"~되는 걸로\", \"~없는 걸로\", \"~이면 안 돼요\"처럼 상품을 고르는 조건으로 말한 것만 뽑으세요.\n"
    "- 투자 목적, 기간, 금액, 상품 종류는 뽑지 마세요. 따로 다룹니다.\n"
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
    shown = {rec.product_id for rec in result.recommendations}
    met = {check.need for check in result.need_checks if check.answer == "맞음" and check.product_id in shown}
    return [need for need in result.needs if need not in met]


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
