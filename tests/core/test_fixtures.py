import pytest
from pydantic import ValidationError

from core.fixtures import get_customer, load_customers, load_products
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
