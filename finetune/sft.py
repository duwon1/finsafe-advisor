"""학습 글의 모양과 이유 문장의 엄격한 검사.

프롬프트는 채점기(eval.score.score_item)가 보내는 글과 한 글자도 다르면 안 된다. 채점 코드는 지문에 들어 있어
고칠 수 없으므로 같은 입력을 여기서 따로 만들고, 테스트가 둘이 같은지 본다.
"""
import json
import unicodedata
from collections.abc import Iterable

from pydantic import BaseModel

from agents.recommender import DESCRIPTION_LIMIT, build_recommend_prompt
from core.models import Conditions, Customer, Product, Reason, Recommendation
from eval.exam import ExamItem
from rules.fact_check import fact_check, find_quote
from rules.suitability import check_suitability

ANSWER_END = "<|im_end|>"

MIN_TEXT_LEN = 15
MAX_TEXT_LEN = 200
# 고객에게 할 말이 아니라 프롬프트나 답 형식을 가리키는 말
BANNED_WORDS = ("후보", "정답", "JSON", "quote", "product_id", "상품 설명")


class SftExample(BaseModel):
    item_id: str
    prompt: str
    answer: str


def render_prompt(system: str, user: str) -> str:
    """Ollama가 생각 모드를 끄고 모델에 보내는 글. 앞뒤 공백도 그대로 둔다."""
    return (f"<|im_start|>system\n{system}<|im_end|>\n"
            f"<|im_start|>user\n{user}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n")


def exam_user_prompt(item: ExamItem, conditions: Conditions, by_id: dict[str, Product]) -> str:
    """score_item이 이 문항에 보내는 user 글."""
    customer = Customer(customer_id="exam", label="평가", gender="언급 없음", age="언급 없음",
                        job="언급 없음", risk_type=item.risk_type)
    allowed = check_suitability(item.risk_type, [by_id[pid] for pid in item.candidate_ids]).allowed
    return build_recommend_prompt(customer, item.question, conditions, allowed)


def _quoted(text: str) -> str:
    return json.dumps(text, ensure_ascii=False)


def _format_recommendation(recommendation: Recommendation) -> str:
    reasons = ",\n".join(f'        {{"text": {_quoted(r.text)}, "quote": {_quoted(r.quote)}}}'
                         for r in recommendation.reasons)
    return ("    {\n"
            f'      "product_id": {_quoted(recommendation.product_id)},\n'
            f'      "reasons": [\n{reasons}\n      ]\n'
            "    }")


def format_answer(recommendations: list[Recommendation]) -> str:
    """지금 모델이 쓰는 JSON 모양 그대로: 이유 하나가 한 줄이다."""
    body = ",\n".join(_format_recommendation(r) for r in recommendations)
    return f'{{\n  "recommendations": [\n{body}\n  ]\n}}'


def reason_key(text: str) -> str:
    """중복을 볼 때 쓰는 글: 공백을 뺀다. reason_problem의 seen에는 이 값을 넣는다."""
    return "".join(text.split())


def _letters(text: str) -> str:
    """공백과 문장부호, 기호를 뺀 글. 숫자와 글자는 남긴다."""
    return "".join(ch for ch in text if not ch.isspace() and unicodedata.category(ch)[0] not in "PS")


def _is_copy(text: str, quote: str) -> bool:
    a, b = _letters(text), _letters(quote)
    return a in b or b in a


def reason_problem(reason: Reason, product: Product, allowed_numbers: set[str],
                   product_ids: Iterable[str], seen: set[str]) -> str | None:
    """학습 자료에 넣을 수 없는 이유면 처음 걸린 사유의 이름을, 괜찮으면 None을 돌려준다.

    product_ids: 프롬프트에 보인 후보 상품 ID. seen: 이미 쓴 이유들의 reason_key. 여기서는 고치지 않는다.
    """
    text = reason.text
    ids = list(dict.fromkeys([*product_ids, product.product_id]))
    # 채점 때처럼 다른 후보의 ID 속 숫자를 틀린 숫자로 세지 않게, ID마다 상품 자리를 채워 준다.
    candidates = [product.model_copy(update={"product_id": pid}) for pid in ids]
    kept = fact_check([Recommendation(product_id=product.product_id, reasons=[reason])],
                      candidates, allowed_numbers).kept
    if not kept:
        return "사실 검증"
    source = kept[0].reasons[0].quote   # find_quote가 돌려준 원문 구절
    # 보이는 부분만으로 찾아도 같은 구절이 나와야 통째로 보이는 것이다.
    if find_quote(reason.quote, product.description[:DESCRIPTION_LIMIT]) != source:
        return "안 보이는 인용"
    if not MIN_TEXT_LEN <= len(text) <= MAX_TEXT_LEN:
        return "길이"
    if _is_copy(text, reason.quote) or _is_copy(text, source):
        return "베낌"
    if any(word in text for word in (*ids, *BANNED_WORDS)):
        return "금지 낱말"
    if len(text.splitlines()) > 1 or not text.endswith(("다.", "요.")):
        return "문장 모양"
    if reason_key(text) in seen:
        return "중복"
    return None
