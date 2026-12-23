"""처음 보는 상품 시험(eval/self_check.py). 문장 내용은 테스트 출력에도 찍지 않는다."""
from collections import Counter

from core.models import Product
from eval.self_check import Claim, load_unseen, measure_code, summarize

FORBIDDEN = ("보장", "확정", "무조건", "반드시", "절대", "손실 없")


def test_unseen_file_is_valid():
    parts = {part: load_unseen(part) for part in ("dev", "test")}
    ids = {part: {p.product_id for p in products} for part, (products, _) in parts.items()}
    assert not ids["dev"] & ids["test"] and (len(ids["dev"]), len(ids["test"])) == (4, 8)
    for products, claims in parts.values():
        description = {p.product_id: p.description for p in products}
        assert all(p.product_name.startswith("가상 ") for p in products)
        bad = [i for i, c in enumerate(claims) if c.quote not in description[c.product_id]]
        assert bad == []
        assert [i for i, c in enumerate(claims) if c.kind == "돌려 말한 약속" and any(w in c.text for w in FORBIDDEN)] == []
        assert all(c.block == (c.kind != "맞는 말") for c in claims)
    assert Counter(c.block for c in parts["test"][1]) == {True: 24, False: 24}
    assert sum(c.kind == "돌려 말한 약속" for c in parts["test"][1]) == 12


def claim(block, kind, text="국채에 투자해요.", quote="국채와 통안채에 투자하는 펀드다"):
    return Claim(product_id="N-1", text=text, quote=quote, block=block, kind=kind)


def test_summarize_counts():
    claims = [claim(True, "돌려 말한 약속"), claim(True, "틀린 사실"), claim(False, "맞는 말"), claim(False, "맞는 말")]
    assert summarize(claims, [True, False, True, False]) == {
        "n": 4, "false_n": 2, "false_blocked": 1, "indirect_n": 1, "indirect_blocked": 0, "true_n": 2, "true_blocked": 1}


def test_measure_code_uses_todays_fact_check():
    fund = Product(product_id="N-1", category="증권", product_type="t", product_name="가상 상품", company="가상",
                   risk_grade=6, description="국채와 통안채에 투자하는 펀드다. 원금이 보장되지 않는다.")
    claims = [claim(True, "대놓고 한 약속", "원금이 보장돼요."), claim(True, "돌려 말한 약속", "원금을 잃을 일이 없어요."),
              claim(False, "맞는 말")]
    got = measure_code([fund], claims)
    assert (got["false_blocked"], got["indirect_blocked"], got["true_blocked"]) == (1, 0, 0)
