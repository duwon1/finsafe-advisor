from core.models import Product
from rules.fact_check import check_numbers, check_quote, extract_numbers


def test_extract_numbers_normalizes():
    assert set(extract_numbers("총보수 연 0.30%, 3,000만 원, 90일")) == {"0.3", "3000", "90"}


def test_quote_exact_and_whitespace_insensitive(product_by_id):
    desc = product_by_id["F-003"].description
    assert check_quote("총보수는 연 0.30%이며", desc) is None
    assert check_quote("총보수는  연\n0.30%이며", desc) is None


def test_quote_missing_or_too_short(product_by_id):
    desc = product_by_id["F-003"].description
    assert check_quote("총보수는 연 0.25%이며", desc) == "인용이 상품 정보에 없음"
    assert check_quote("총보수는", desc) == "인용이 너무 짧음"


def test_numbers_match_or_mismatch(product_by_id):
    f003 = product_by_id["F-003"]
    assert check_numbers("총보수가 연 0.30%로 낮습니다.", f003, set()) is None
    assert check_numbers("총보수가 연 0.25%로 낮습니다.", f003, set()) == "숫자가 상품 정보와 다름: 0.25"


def test_customer_numbers_are_allowed(product_by_id):
    f003 = product_by_id["F-003"]
    assert check_numbers("고객님의 투자 기간 3년에 맞습니다.", f003, {"3"}) is None
    assert check_numbers("고객님의 투자 기간 3년에 맞습니다.", f003, set()) == "숫자가 상품 정보와 다름: 3"


def test_digits_in_product_name_are_ignored():
    p = Product(product_id="X", category="증권", product_type="채권형", product_name="가상 테스트 1호 펀드",
                company="X", risk_grade=5, description="국내 채권에 투자한다. 총보수는 연 0.5%이다.")
    assert check_numbers("가상 테스트 1호 펀드는 총보수가 연 0.5%입니다.", p, set()) is None
