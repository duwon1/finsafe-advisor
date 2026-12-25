"""고객이 상품을 정하기 전에 묻는 질문 하나. 시험이 아니라, 손해를 볼 수 있다는 것을 알고 고르게 하려는 것이다(설계 3장 ③)."""
import random
from collections.abc import Callable

from pydantic import BaseModel

from agents.explain import Source
from agents.llm import LLM
from agents.understanding import loss_moment
from core.models import Product

UNSURE = "잘 모르겠어요"
ASK_WHEN, NO_LOSS = "이 상품은 어떤 때 손해를 볼 수 있을까요?", "손해 볼 일이 없어요"
ASK_PRINCIPAL, KEPT, NOT_KEPT = "이 상품은 원금이 보장될까요?", "네, 보장돼요", "아니요, 원금을 잃을 수 있어요"
PRINCIPAL_LESSON = "이 상품은 원금이 보장되지 않아요. 넣은 돈보다 적게 돌려받을 수 있어요."
PRINCIPAL_SOURCE = Source(label="상품 정보", text="원금 보장 여부: 보장 아님")


class Quiz(BaseModel):
    product_id: str
    question: str
    options: list[str]
    answer: str
    topic: str       # 무엇을 물었는지. 요약에 물은 것만 적기 위해 남긴다
    lesson: str      # 맞혔을 때 확인해 주고, 틀렸을 때 다시 설명하는 말
    source: Source
    tries: int = 0


def _mixed(options: list[str], shuffle: Callable[[list], None] | None) -> list[str]:
    """"잘 모르겠어요"는 늘 맨 뒤에 둔다. 찾기 쉽고, 자리로 정답을 짐작하게 하지도 않는다."""
    (shuffle or random.shuffle)(options)
    return [*options, UNSURE]


def make_quiz(product: Product, loss: str | None, llm: LLM, shuffle: Callable[[list], None] | None = None) -> Quiz:
    """원금이 보장되지 않는 상품에만 쓴다. loss는 상품 설명에서 찾은 손해 문장이다."""
    when = loss_moment(loss, llm) if loss else None
    options = _mixed([when, NO_LOSS] if when else [KEPT, NOT_KEPT], shuffle)
    if when:
        return Quiz(product_id=product.product_id, question=ASK_WHEN, options=options, answer=when,
                    topic="손해를 볼 수 있는 경우를", lesson=f"{when} 손해를 볼 수 있어요.", source=Source(label="상품 설명", text=loss))
    return Quiz(product_id=product.product_id, question=ASK_PRINCIPAL, options=options, answer=NOT_KEPT,
                topic="원금을 잃을 수 있다는 것을", lesson=PRINCIPAL_LESSON, source=PRINCIPAL_SOURCE)


def once_more(quiz: Quiz) -> Quiz:
    return quiz.model_copy(update={"tries": quiz.tries + 1, "options": _mixed(quiz.options[:-1], None)})
