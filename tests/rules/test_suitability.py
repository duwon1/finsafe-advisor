import pytest

from core.models import Product
from rules.suitability import check_suitability, is_subject, is_suitable


def make(grade, category="증권"):
    return Product(product_id="X", category=category, product_type="t", product_name="X",
                   company="X", risk_grade=grade, description="X")


@pytest.mark.parametrize("risk_type, lowest_ok", [
    ("공격투자형", 1), ("적극투자형", 2), ("위험중립형", 4), ("안정추구형", 5), ("안정형", 6)])
def test_grade_boundary(risk_type, lowest_ok):
    assert is_suitable(risk_type, make(lowest_ok))
    assert is_suitable(risk_type, make(6))
    if lowest_ok > 1:
        assert not is_suitable(risk_type, make(lowest_ok - 1))


def test_protection_insurance_is_not_subject(product_by_id):
    assert not is_subject(product_by_id["F-012"])
    assert is_suitable("안정형", product_by_id["F-012"])


def test_variable_insurance_is_checked(product_by_id):
    assert not is_suitable("위험중립형", product_by_id["F-011"])


def test_deposit_without_grade_is_allowed():
    """보통 예금은 적합성원칙의 대상이 아니다. 등급이 없는 증권은 그대로 뺀다."""
    assert is_suitable("안정형", make(None, category="예금"))
    assert not is_suitable("안정형", make(5, category="예금"))   # 등급이 있으면 예금이라고 적혀 있어도 견준다
    assert not is_suitable("안정형", make(None))


def test_securities_without_grade_is_excluded():
    result = check_suitability("공격투자형", [make(None)])
    assert result.allowed == []
    assert result.exclusions[0].reason == "위험등급 정보 없음"


def test_stable_customer_on_fixtures(products):
    result = check_suitability("안정형", products)
    assert [p.product_id for p in result.allowed] == ["F-001", "F-002", "F-012"]
    assert len(result.exclusions) == 9
    f008 = next(e for e in result.exclusions if e.product_id == "F-008")
    assert f008.reason == "상품 위험 2등급, 안정형 허용 범위(6등급) 밖"
    assert f008.product_name == "가상 누리 코리아성장 증권투자신탁[주식]"
    assert f008.basis == "금융소비자보호법 제17조 제3항"


def test_range_text_for_neutral_customer(product_by_id):
    result = check_suitability("위험중립형", [product_by_id["F-007"]])
    assert result.exclusions[0].reason == "상품 위험 3등급, 위험중립형 허용 범위(4~6등급) 밖"
