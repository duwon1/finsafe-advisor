"""적합성을 통과한 후보 중에서 2~4개를 골라, 이유마다 상품 설명의 인용을 붙여 추천한다."""
from pydantic import BaseModel

from agents.llm import LLM
from core.models import Conditions, Customer, Product, Recommendation

MAX_RECOMMENDATIONS = 4
DESCRIPTION_LIMIT = 2000   # 프롬프트에 넣는 상품 설명 길이. 사실 검증은 전체 설명을 본다

RECOMMEND_SYSTEM_PROMPT = (
    "당신은 금융 상담 보조 도구입니다. 주어진 후보 상품 중에서만 고객에게 맞는 상품을 고르세요. "
    "후보에 없는 상품은 절대 고르지 마세요.\n"
    "- 후보가 2개 이상이면 2~4개를, 후보가 1개면 그 1개를 고르세요.\n"
    "- 상품마다 reasons에 추천 이유를 문장 단위로 쓰세요.\n"
    "- 이유 문장마다 quote에 그 상품 설명에서 글자 그대로 베낀 구절을 붙이세요. 고쳐 쓰거나 지어내지 마세요.\n"
    "- 원금 보장, 확정 수익 같은 단정 표현을 쓰지 마세요.\n"
    "- 숫자는 상품 설명에 적힌 그대로 쓰세요.\n"
    "JSON으로만 답하세요."
)


class RecommenderOutput(BaseModel):
    recommendations: list[Recommendation]


def _or(value, default: str) -> str:
    return default if value is None else str(value)


def build_recommend_prompt(customer: Customer, question: str,
                           conditions: Conditions | None, products: list[Product]) -> str:
    lines = [
        f"고객 나이: {customer.age}",
        f"고객 직업: {customer.job}",
        f"고객 위험 성향: {_or(customer.risk_type, '진단 결과 없음')}",
        f"고객 질문: {question}",
    ]
    if conditions is not None:
        lines += [
            f"투자 목적: {_or(conditions.purpose, '언급 없음')}",
            f"투자 기간(개월): {_or(conditions.period_months, '언급 없음')}",
            f"투자 금액(원): {_or(conditions.amount_won, '언급 없음')}",
        ]
    lines.append("")
    lines.append("후보 상품:")
    for p in products:
        lines += [
            f"- 상품 ID: {p.product_id}",
            f"  이름: {p.product_name}",
            f"  위험등급: {_or(p.risk_grade, '해당 없음')}",
            f"  설명: {p.description[:DESCRIPTION_LIMIT]}",
        ]
    return "\n".join(lines)


def recommend(customer: Customer, question: str, conditions: Conditions | None,
              products: list[Product], llm: LLM) -> list[Recommendation]:
    if not products:
        return []
    prompt = build_recommend_prompt(customer, question, conditions, products)
    output = llm.chat_json(RECOMMEND_SYSTEM_PROMPT, prompt, RecommenderOutput)
    seen: set[str] = set()
    unique: list[Recommendation] = []
    for r in output.recommendations:
        if r.product_id not in seen:
            seen.add(r.product_id)
            unique.append(r)
    return unique[:MAX_RECOMMENDATIONS]
