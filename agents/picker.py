"""후보 가운데 고객에게 맞는 상품을 번호로 고른다. 이유는 쓰지 않는다.

이렇게 답하도록 Gemma를 학습시켰다(docs/specs/2026-12-24-gemma-finetune.md). 학습할 때와 쓸 때의 글이 다르면 안 되므로
학습 자료를 만드는 finetune/pick.py도 여기의 글을 쓴다. 고치면 다시 학습하고 다시 재야 한다.
"""
from pydantic import BaseModel

from agents.llm import LLM, LLMOutputError
from agents.recommender import MAX_RECOMMENDATIONS
from core.models import Customer, Product, RiskType

PICK_LIMIT = 300   # 학습할 때 보여 준 상품 설명의 길이(글자)

PICK_SYSTEM_PROMPT = (
    "당신은 금융 상담 보조 도구입니다. 고객의 질문을 읽고, 번호가 붙은 후보 상품 중에서 그 고객에게 가장 잘 맞는 상품을 고르세요.\n"
    "- 후보가 3개 이상이면 2개나 3개를 고르세요.\n"
    "- 고른 상품의 번호만 JSON으로 답하세요. 설명은 쓰지 마세요.\n"
    '- 모양: {"picks": [번호, 번호]}')


class PickOutput(BaseModel):
    picks: list[int]


def pick_prompt(question: str, risk_type: RiskType | None, products: list[Product], limit: int = PICK_LIMIT) -> str:
    lines = [f"고객 투자성향: {risk_type or '진단 결과 없음'}", f"고객 질문: {question}", "", "후보 상품:"]
    for number, p in enumerate(products, 1):
        lines += [f"{number}번 상품", f"  이름: {p.product_name}", f"  위험등급: {p.risk_grade or '해당 없음'}",
                  f"  설명: {p.description[:limit]}"]
    return "\n".join(lines)


def pick(customer: Customer, question: str, products: list[Product], llm: LLM) -> list[str]:
    """고른 상품의 ID. 없는 번호와 겹친 번호는 뺀다."""
    if not products:
        return []
    numbers = llm.chat_json(PICK_SYSTEM_PROMPT, pick_prompt(question, customer.risk_type, products), PickOutput).picks
    real = [n for n in dict.fromkeys(numbers) if 1 <= n <= len(products)]
    if numbers and not real:
        raise LLMOutputError(f"없는 번호만 골랐습니다: {numbers}")
    return [products[n - 1].product_id for n in real[:MAX_RECOMMENDATIONS]]
