import pytest
from pydantic import ValidationError

from core.fixtures import get_customer, load_customers, load_products, load_terms
from core.models import Product


def test_load_products_reads_all_fixture_products():
    by_id = {p.product_id: p for p in load_products()}
    assert len(by_id) == 12
    assert by_id["F-010"].risk_grade == 1
    assert by_id["F-012"].risk_grade is None
    assert not any(p.principal_protected for p in by_id.values())


def test_load_customers_keeps_missing_risk_type():
    by_id = {c.customer_id: c for c in load_customers()}
    assert by_id["C-A"].risk_type == "안정형"
    assert by_id["C-D"].risk_type is None
    assert by_id["C-C"].demo_questions[1].scenario == "조건 부족 (추가 질문)"


def test_product_rejects_grade_outside_1_to_6():
    with pytest.raises(ValidationError):
        Product(product_id="X", category="증권", product_type="주식형",
                product_name="X", company="X", risk_grade=7, description="X")


def test_get_customer_unknown_id_raises_key_error():
    with pytest.raises(KeyError):
        get_customer("C-Z")


def test_terms_are_easy_to_read_and_say_where_they_came_from():
    terms = {t.word: t for t in load_terms()}
    assert len(terms) == len(load_terms()) and 80 <= len(terms) <= 120
    own = {"모투자신탁", "자투자신탁", "환헤지", "환위험", "장내파생상품", "상장지수"}   # 사전에 없어 직접 쓰기로 한 것 (설계 5장)
    assert own <= {word for word, t in terms.items() if t.source == "직접 씀"}
    assert "평균 기간" in terms["듀레이션"].meaning and terms["듀레이션"].source.endswith("직접 고침")   # 사전에는 다른 낱말의 풀이가 적혀 있다
    assert "1억 원" in terms["예금자보호"].meaning   # 사전에는 옛 한도(5천만 원)가 적혀 있다
    assert "40%" in terms["재간접"].meaning   # 사전에는 옛 기준(50%)이 적혀 있다
    assert all(10 <= len(t.meaning) <= 150 for t in terms.values())
