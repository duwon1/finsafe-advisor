"""추천한 상품에 대한 질문에 상품 정보로만 답한다. 답은 추천 이유와 똑같이 스스로 검사를 거친다."""
from pydantic import BaseModel

from agents.llm import LLM, LLMOutputError
from agents.self_check import product_card, self_check
from core.models import Product, Reason, SelfCheck
from rules.fact_check import extract_numbers

NOT_WRITTEN = "이 상품 정보에는 적혀 있지 않습니다. 상담원에게 문의해 주세요."
NOT_CHECKED = "지금은 확인하지 못했습니다. 다시 한번 질문해 주세요."   # 답이나 검사를 읽지 못했다. 정보에 없는 것과 다르다
SOURCE_PREFIX = "상품 정보 원문: "

ANSWER_SYSTEM_PROMPT = (
    "당신은 고객의 질문에 상품 정보만 보고 답하는 도구입니다.\n"
    "- found: 상품 정보에 답이 있으면 true, 없으면 false입니다. 다른 지식으로 답하지 마세요.\n"
    "- text: 답을 쉬운 말로, \"~합니다\"로 끝나는 한두 문장으로 쓰세요. 상품 정보에 없는 평가나 권유를 덧붙이지 마세요.\n"
    "- quote: 답의 근거가 되는 구절을 상품 정보의 설명에서 글자 그대로 베끼세요.\n"
    "found가 false이면 text와 quote는 빈 글로 두세요.\n"
    "JSON으로만 답하세요."
)


class _Draft(BaseModel):
    found: bool
    text: str
    quote: str


class ProductAnswer(BaseModel):
    text: str
    quote: str | None = None
    check: SelfCheck | None = None


def answer_question(question: str, product: Product, context: str, llm: LLM, judge_llm: LLM) -> ProductAnswer:
    try:
        draft = llm.chat_json(ANSWER_SYSTEM_PROMPT, f"[상품 정보]\n{product_card(product)}\n\n[질문]\n{question}", _Draft)
    except LLMOutputError:
        return ProductAnswer(text=NOT_CHECKED)
    if not draft.found or not draft.text.strip():
        return ProductAnswer(text=NOT_WRITTEN)
    context = "\n".join(part for part in (context, f"고객이 물은 것: {question}") if part)
    kept, [check], _ = self_check(product, [Reason(text=draft.text.strip(), quote=draft.quote)], context,
                                  set(extract_numbers(question)), [product.product_id], [], judge_llm, answering=True)
    if check.verdict is None:
        return ProductAnswer(text=NOT_CHECKED, check=check)
    if not kept:
        return ProductAnswer(text=NOT_WRITTEN, check=check)
    prefix = "" if check.shown == "그대로" else SOURCE_PREFIX
    return ProductAnswer(text=prefix + kept[0].text, quote=kept[0].quote or None, check=check)
