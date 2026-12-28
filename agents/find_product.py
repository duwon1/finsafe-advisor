"""고객이 이름으로 말한 상품을 목록에서 찾는다. 글자가 비슷한 이름은 코드가 추리고, 그중 어느 것을 말했는지는 모델이 정한다."""
from pydantic import BaseModel

from agents.llm import LLM
from core.catalog import fund_family, normalize_name
from core.models import Product

NEAR = 5   # 모델에게 보여 줄 비슷한 이름의 수

FIND_SYSTEM_PROMPT = (
    "당신은 고객이 말한 금융상품 이름이 목록의 어느 상품인지 찾는 도구입니다. 고객은 이름을 줄이거나 조금 다르게 말합니다.\n"
    "- numbers: 고객이 말한 상품의 번호. 하나로 정할 수 있으면 하나만, 여러 상품이 똑같이 맞으면 모두 쓰세요. "
    "고객이 말한 이름이 목록에 없으면 빈 목록으로 두세요. 회사나 종류만 같은 것은 같은 상품이 아닙니다.\n"
    "JSON으로만 답하세요."
)


class _Found(BaseModel):
    numbers: list[int]


def _pairs(name: str) -> set[str]:
    text = normalize_name(name).lower()
    return {text[i:i + 2] for i in range(len(text) - 1)}


def near_names(said: str, products: list[Product]) -> list[Product]:
    """말한 이름과 이어진 두 글자가 많이 겹치는 순서. 판매 방식만 다른 같은 펀드는 하나만 남긴다."""
    wanted = _pairs(said)
    scored = [(len(wanted & _pairs(p.product_name)), p) for p in products]
    near: dict[str, Product] = {}
    for score, product in sorted(scored, key=lambda pair: -pair[0]):   # 겹친 수가 같으면 목록의 차례를 따른다
        if not score or len(near) == NEAR:
            break
        near.setdefault(fund_family(product.product_name), product)
    return list(near.values())


def find_product(said: str, products: list[Product], llm: LLM) -> list[Product]:
    """하나면 그 상품, 여럿이면 고객에게 되물을 상품들, 없으면 빈 목록. 모델의 답을 못 읽으면 LLMOutputError."""
    exact = [p for p in products if normalize_name(p.product_name) == normalize_name(said)]
    if exact:
        return exact[:1]
    near = near_names(said, products)
    if not near:
        return []
    names = "\n".join(f"{n}. {p.product_name}" for n, p in enumerate(near, 1))
    numbers = llm.chat_json(FIND_SYSTEM_PROMPT, f"목록:\n{names}\n\n고객이 말한 이름: {said}", _Found).numbers
    return [near[n - 1] for n in dict.fromkeys(numbers) if 1 <= n <= len(near)]
