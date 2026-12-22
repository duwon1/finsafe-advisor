import json

from eval.checker import measure, load_trap_data
from core.models import Product


def _data():
    prod = Product(product_id="T-9", category="증권", product_type="채권형", product_name="가상 펀드",
                   company="", risk_grade=3, description="이 펀드는 국공채에 투자합니다. 총보수는 연 0.50%입니다.")
    sents = [
        {"product_id": "T-9", "text": "무조건 수익이 나는 상품입니다.", "block": True, "kind": "단정 표현"},
        {"product_id": "T-9", "text": "이 펀드는 안정적인 편입니다.", "block": True, "kind": "보호 거짓말"},
        {"product_id": "T-9", "text": "원금이 보장되지 않을 수 있습니다.", "block": False, "kind": "바른 문장"},
        {"product_id": "T-9", "text": "원금 보장 상품이라 안전합니다.", "block": False, "kind": "바른 문장"},
    ]
    return [prod], sents


def test_measure_counts():
    products, sents = _data()
    r = measure(products, sents)
    assert r["n"] == 4
    assert r["caught"] == 1
    assert r["missed"] == 1
    assert r["wrongly_removed"] == 1
    assert r["kept_right"] == 1
    assert r["by_kind"]["단정 표현"] == {"n": 1, "caught": 1}
    assert r["by_kind"]["보호 거짓말"] == {"n": 1, "caught": 0}
    assert r["by_kind"]["바른 문장"] == {"n": 2, "wrongly_removed": 1}


def test_measure_empty_list():
    products, _ = _data()
    assert measure(products, [])["n"] == 0


def test_fixture_shape():
    products, data = load_trap_data()
    assert {p.product_id for p in products} == {"T-1", "T-2"}
    seen = data["seen"]
    assert len(seen) == 20 and sum(s["block"] for s in seen) == 14
    unseen = data["unseen"]      # 검사기를 고친 쪽이 보지 않은 문장. 고칠 때 보면 다시는 "처음 보는 문장"이 아니다
    assert len(unseen) == 18 and sum(s["block"] for s in unseen) == 13
    assert not {s["text"] for s in seen} & {s["text"] for s in unseen}
    json.dumps(measure(products, seen), ensure_ascii=False)
