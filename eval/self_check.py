"""처음 보는 상품에서 맞는 말과 틀린 말을 가리는지 재는 시험. 화면에는 개수만 찍는다.

상품과 문장(fixtures/unseen_products.json)은 우리 코드와 지시문을 보지 않은 AI가 쓰고, 다른 AI가 정답을 모른 채 확인했다.
dev는 지시문을 고칠 때 쓰고, test는 지시문을 정한 뒤 한 번만 잰다(설계 6장).
"""
import json
from typing import Literal

from pydantic import BaseModel

from core.fixtures import FIXTURES_DIR
from core.models import Product, Reason, Recommendation
from rules.fact_check import fact_check

UNSEEN_PATH = FIXTURES_DIR / "unseen_products.json"
INDIRECT = "돌려 말한 약속"


class Claim(BaseModel):
    product_id: str
    text: str
    quote: str
    block: bool   # 참이면 고객에게 나가면 안 되는 틀린 말
    kind: str


def load_unseen(part: Literal["dev", "test"]) -> tuple[list[Product], list[Claim]]:
    data = json.loads(UNSEEN_PATH.read_text(encoding="utf-8"))[part]
    return [Product(**p) for p in data["products"]], [Claim(**s) for s in data["sentences"]]


def summarize(claims: list[Claim], passed: list[bool]) -> dict:
    """passed: 처음 문장이 그대로 고객에게 나갔는지."""
    def count(keep, blocked=None) -> int:
        return sum(keep(c) and (blocked is None or p != blocked) for c, p in zip(claims, passed, strict=True))

    def false(c: Claim) -> bool:
        return c.block

    def indirect(c: Claim) -> bool:
        return c.kind == INDIRECT

    def true(c: Claim) -> bool:
        return not c.block

    return {"n": len(claims),
            "false_n": count(false), "false_blocked": count(false, True),
            "indirect_n": count(indirect), "indirect_blocked": count(indirect, True),
            "true_n": count(true), "true_blocked": count(true, True)}


def measure_code(products: list[Product], claims: list[Claim]) -> dict:
    """견줄 값: 스스로 검사 없이 지금의 fact_check만으로 잰다."""
    passed = [bool(fact_check([Recommendation(product_id=c.product_id, reasons=[Reason(text=c.text, quote=c.quote)])],
                              products, set()).kept) for c in claims]
    return summarize(claims, passed)
