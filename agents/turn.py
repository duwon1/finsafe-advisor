"""고객이 방금 한 말이 무엇을 하려는 말인지 읽는다."""
from typing import Literal

from pydantic import BaseModel

from agents.llm import LLM, LLMOutputError

TURN_SYSTEM_PROMPT = (
    "당신은 금융상품 상담 대화에서 고객이 방금 한 말의 종류를 가리는 도구입니다. kind에 하나를 고르세요.\n"
    "- 원하는 것: 찾는 상품, 목적, 기간, 금액, 조건을 말하거나 바꾼다. 상품을 추천해 달라는 말, 더 나은 것으로 다시 골라 달라거나 다른 상품이 있는지 묻는 말, 물은 것에 답한 말도 여기에 든다. "
    "거절하는 말로 시작해도 기간, 금액, 종류 같은 바라는 것을 새로 말하면 여기에 든다.\n"
    "- 상품 질문: 추천해 보여 준 상품이나, 이름을 말한 다른 상품에 대해 묻는다. 어느 상품인지 말하지 않아도 여기에 든다. "
    "금융 낱말의 뜻이나 세금, 연금, 보험, 예금자보호, 주식 같은 금융의 제도와 원리를 묻는 말도 여기에 든다. "
    "추천해 보여 준 상품이 있을 때, 그 가운데 무엇이 나은지 묻거나 둘 중에 골라 달라거나 하나만 찍어 달라는 말, 얼마를 벌지 묻거나 계산해 달라는 말, 예금, 주식, 금 같은 것과 견주는 말, 자기 사정에 넣어도 되는지 걱정하는 말도 여기에 든다. "
    "\"~해도 되나요?\"처럼 되는지 묻는 말은 금액이나 기간이 들어 있어도 여기에 든다.\n"
    "- 고름: 추천해 보여 준 상품 가운데 하나로 정하겠다고 한다. 이름을 말한 다른 상품으로 정하겠다는 말도 여기에 든다.\n"
    "- 그냥 추천: 바로 앞에서 물은 것을 모르거나 정하지 못했다고 하거나, 더 묻지 말고 추천해 달라고 한다.\n"
    "- 좋아요: 바로 앞에서 \"보여 드릴까요?\"처럼 제안한 것을 받아들인다.\n"
    "- 싫어요: 바로 앞의 제안이나 추천을 거절하고, 새로 바라는 것은 말하지 않는다.\n"
    "- 그 밖: 인사, 고맙다는 말, 금융상품 상담과 관계없는 말이다.\n"
    "product_number에는 고객이 가리킨 상품의 번호를 쓰고, 가리킨 상품이 없으면 null로 두세요.\n"
    "product_name에는 고객이 추천해 보여 준 상품이 아닌 다른 상품을 이름으로 말했으면 그 이름을 말한 그대로 쓰고, 아니면 빈 글로 두세요. "
    "\"주식형 펀드\"나 \"예금\"처럼 종류만 말한 것과 지수, 회사의 이름은 상품 이름이 아닙니다.\n"
    "JSON으로만 답하세요."
)

Kind = Literal["원하는 것", "상품 질문", "고름", "그냥 추천", "좋아요", "싫어요", "그 밖"]


class Turn(BaseModel):
    kind: Kind
    product_number: int | None = None
    product_name: str = ""   # 추천하지 않은 상품을 말했을 때의 이름


def read_turn(text: str, last_message: str, shown: list[str], llm: LLM, other: str | None = None) -> Turn:
    """shown은 추천해 보여 준 상품의 이름, other는 바로 앞에서 이름으로 물은 다른 상품이다."""
    lines = ["추천해 보여 준 상품:", *(f"{n}. {name}" for n, name in enumerate(shown, 1))] if shown else ["추천해 보여 준 상품: 없음 (이름을 말한 상품에 대해 물으면 상품 질문이다)"]
    if other:
        lines.append(f"바로 앞에서 물은 다른 상품: {other}\n"
                     "(번호나 \"둘 다\"처럼 추천해 보여 준 상품을 가리키는 말 없이 상품을 물으면 이 상품을 이어서 묻는 것이다. 그때는 product_name에 이 이름을 쓴다. "
                     "고객이 또 다른 상품의 이름을 새로 말했으면 새로 말한 이름을 쓴다)")
    prompt = "\n".join([*lines, f"바로 앞에 한 말: {last_message or '없음'}", f"고객이 방금 한 말: {text}"])
    try:
        turn = llm.chat_json(TURN_SYSTEM_PROMPT, prompt, Turn)
    except LLMOutputError:   # 못 알아들었으면 원하는 것으로 보고 조건을 읽는다
        return Turn(kind="원하는 것")
    if turn.product_number is not None and not 1 <= turn.product_number <= len(shown):
        turn.product_number = None
    turn.product_name = turn.product_name.strip()
    return turn
