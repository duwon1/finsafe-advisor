"""고객이 방금 한 말이 무엇을 하려는 말인지 읽는다."""
from typing import Literal

from pydantic import BaseModel

from agents.llm import LLM, LLMOutputError

TURN_SYSTEM_PROMPT = (
    "당신은 금융상품 상담 대화에서 고객이 방금 한 말의 종류를 가리는 도구입니다. kind에 하나를 고르세요.\n"
    "- 원하는 것: 찾는 상품, 목적, 기간, 금액, 조건을 말하거나 바꾼다. 상품을 추천해 달라는 말과, 물은 것에 답한 말도 여기에 든다. "
    "거절하는 말로 시작해도 기간, 금액, 종류 같은 바라는 것을 새로 말하면 여기에 든다.\n"
    "- 상품 질문: 추천해 보여 준 상품에 대해 묻는다. 어느 상품인지 말하지 않아도 여기에 든다.\n"
    "- 고름: 추천해 보여 준 상품 가운데 하나로 정하겠다고 한다.\n"
    "- 그냥 추천: 바로 앞에서 물은 것을 모르거나 정하지 못했다고 하거나, 더 묻지 말고 추천해 달라고 한다.\n"
    "- 좋아요: 바로 앞에서 \"보여 드릴까요?\"처럼 제안한 것을 받아들인다.\n"
    "- 싫어요: 바로 앞의 제안이나 추천을 거절하고, 새로 바라는 것은 말하지 않는다.\n"
    "- 그 밖: 인사, 고맙다는 말, 금융상품 상담과 관계없는 말이다.\n"
    "product_number에는 고객이 가리킨 상품의 번호를 쓰고, 가리킨 상품이 없으면 null로 두세요.\n"
    "JSON으로만 답하세요."
)

Kind = Literal["원하는 것", "상품 질문", "고름", "그냥 추천", "좋아요", "싫어요", "그 밖"]


class Turn(BaseModel):
    kind: Kind
    product_number: int | None = None


def read_turn(text: str, last_message: str, shown: list[str], llm: LLM) -> Turn:
    """shown은 추천해 보여 준 상품의 이름이다."""
    lines = ["추천해 보여 준 상품:", *(f"{n}. {name}" for n, name in enumerate(shown, 1))] if shown else ["추천해 보여 준 상품: 없음"]
    prompt = "\n".join([*lines, f"바로 앞에 한 말: {last_message or '없음'}", f"고객이 방금 한 말: {text}"])
    try:
        turn = llm.chat_json(TURN_SYSTEM_PROMPT, prompt, Turn)
    except LLMOutputError:   # 못 알아들었으면 원하는 것으로 보고 조건을 읽는다
        return Turn(kind="원하는 것")
    if turn.product_number is not None and not 1 <= turn.product_number <= len(shown):
        turn.product_number = None
    return turn
