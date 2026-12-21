"""고객 질문에서 투자 목적, 기간, 금액만 뽑는다. 위험 성향은 뽑지 않는다."""
from agents.llm import LLM
from core.models import Conditions
from rules.fact_check import extract_numbers

EXTRACT_SYSTEM_PROMPT = (
    "당신은 금융 상담 질문에서 조건을 뽑는 도구입니다. "
    "고객 질문에서 다음 세 가지만 JSON으로 뽑으세요.\n"
    "- purpose: 투자 목적 (문장 그대로 짧게)\n"
    "- period_months: 투자 기간을 개월 수 정수로 (예: 3년 → 36)\n"
    "- amount_won: 투자 금액을 원 단위 정수로 (예: 3천만 원 → 30000000)\n"
    "질문에 나오지 않은 값은 null로 두세요. 추측하거나 지어내지 마세요. "
    "위험 성향(안정형, 공격형 등)은 뽑지 않습니다."
)

FOLLOW_UP_MESSAGE = "추천을 위해 투자 목적, 투자 기간, 투자 금액 중 아시는 것을 알려 주세요."


def extract_conditions(question: str, llm: LLM) -> Conditions:
    return llm.chat_json(EXTRACT_SYSTEM_PROMPT, f"고객 질문: {question}", Conditions)


def needs_more_info(conditions: Conditions) -> bool:
    """세 값이 모두 없을 때만 되묻는다. 하나라도 있으면 추천한다."""
    return (conditions.purpose is None and conditions.period_months is None
            and conditions.amount_won is None)


def condition_numbers(question: str, conditions: Conditions) -> set[str]:
    """고객이 말한 숫자. 추천 문구의 사실 검증에서 틀린 숫자로 보지 않는다.

    extract_numbers가 내는 정규화 형태(쉼표 없음)와 같게 str(int)로 만든다.
    """
    numbers = set(extract_numbers(question))
    months = conditions.period_months
    if months is not None:
        numbers.add(str(months))
        if months % 12 == 0:
            numbers.add(str(months // 12))
    won = conditions.amount_won
    if won is not None:
        numbers.add(str(won))
        if won % 10000 == 0:
            numbers.add(str(won // 10000))
    return numbers
