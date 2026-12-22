"""검사기(fact_check)가 함정 문장을 얼마나 잡는지 재는 명령: python -m eval.checker (개수만 찍는다)"""
import json

from core.fixtures import FIXTURES_DIR
from core.models import Product, Reason, Recommendation
from rules.fact_check import fact_check

TRAP_PATH = FIXTURES_DIR / "trap_sentences.json"


def load_trap_data() -> tuple[list[Product], dict]:
    data = json.loads(TRAP_PATH.read_text(encoding="utf-8"))
    return [Product(**p) for p in data["products"]], data


def _quote_for(product: Product) -> str:
    """상품 설명의 첫 문장. 인용은 맞게 두고 문장 자체만 판정받게 한다."""
    return product.description.split(". ")[0].rstrip(".") + "."


def _is_removed(sentence: dict, product: Product, products: list[Product]) -> bool:
    rec = Recommendation(product_id=product.product_id,
                         reasons=[Reason(text=sentence["text"], quote=_quote_for(product))])
    result = fact_check([rec], products, set())
    return not result.kept


def measure(products: list[Product], sentences: list[dict]) -> dict:
    by_id = {p.product_id: p for p in products}
    out = {"n": len(sentences), "caught": 0, "missed": 0, "wrongly_removed": 0, "kept_right": 0, "by_kind": {}}
    for s in sentences:
        removed = _is_removed(s, by_id[s["product_id"]], products)
        kind = out["by_kind"].setdefault(s["kind"], {"n": 0, ("caught" if s["block"] else "wrongly_removed"): 0})
        kind["n"] += 1
        if s["block"]:
            key = "caught" if removed else "missed"
        else:
            key = "wrongly_removed" if removed else "kept_right"
        out[key] += 1
        if key in kind:
            kind[key] += 1
    return out


def main() -> None:
    products, data = load_trap_data()
    print(json.dumps({"seen": measure(products, data["seen"]), "unseen": measure(products, data["unseen"])},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
