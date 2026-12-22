import pytest

from core.models import Product
from rules.fact_check import check_numbers, check_quote, extract_numbers, find_quote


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


DESC = '총보수는 연 1.5%이다. "투자 원금"의 손실이\n발생할 수 있다.'


@pytest.mark.parametrize("quote, source", [
    ("총보수는연 1.5%이다", "총보수는 연 1.5%이다"),
    ("투자원금의 손실이 발생할수 있다", '투자 원금"의 손실이\n발생할 수 있다'),
    ("“투자 원금”의 손실이 발생", '"투자 원금"의 손실이\n발생할'),
])
def test_quote_ignores_spacing_and_quote_marks(quote, source):
    assert check_quote(quote, DESC) is None
    assert find_quote(quote, DESC) == source


@pytest.mark.parametrize("quote", ["총보수는 연 15%이다", "총보수는 연 1,5%이다", "투자 원금의 손실은 발생할 수 있다"])
def test_quote_keeps_other_characters_strict(quote):
    assert check_quote(quote, DESC) == "인용이 상품 정보에 없음"


def test_blank_quote_is_too_short():
    assert check_quote('  "" ', DESC) == "인용이 너무 짧음"
    assert check_quote('"' * 12, DESC) == "인용이 너무 짧음"


@pytest.mark.parametrize("quote, description", [
    ("5% 이내로 관리된다", "최대 손실률은 15% 이내로 관리된다"),
    ("5%이며 환매수수료는", "총보수는 연 1.5%이며 환매수수료는 없다"),
    (".5%이며 환매수수료는", "총보수는 연 1.5%이며 환매수수료는 없다"),
    ("000만 원 이상 가입할 수 있다", "3,000만 원 이상 가입할 수 있다"),
    ("이 상품의 총보수는 연 1", "이 상품의 총보수는 연 15%이다"),
    ("이 상품의 총보수는 연 1", "이 상품의 총보수는 연 1.5%이다"),
    ("이 상품의 총보수는 연 1.", "이 상품의 총보수는 연 1.5%이다"),
    ("이 상품의 최소 금액은 3", "이 상품의 최소 금액은 3,000원이다"),
])
def test_quote_that_cuts_a_number_is_missing(quote, description):
    assert find_quote(quote, description) is None
    assert check_quote(quote, description) == "인용이 상품 정보에 없음"


def test_quote_uses_the_first_occurrence_that_does_not_cut_a_number():
    desc = "작년에는 15% 이내로 관리된다고 했고 올해는 5% 이내로 관리된다."
    assert check_quote("5% 이내로 관리된다", desc) is None
    assert find_quote("5% 이내로 관리된다", desc) == "5% 이내로 관리된다"


def test_number_at_the_end_of_a_sentence_is_not_cut():
    assert find_quote("이 상품의 위험등급은 3", "이 상품의 위험등급은 3. 환매는 5일 걸린다") == "이 상품의 위험등급은 3"


@pytest.mark.parametrize("quote, description, source", [
    ("투자 원금이 전액 보장되", "투자 원금이 전액 보장되지 않는다", "투자 원금이 전액 보장되지 않는다"),
    ("보장형 상품이며 실적에", "원금 비보장형 상품이며 실적에 따라 변한다", "비보장형 상품이며 실적에"),
    ("투자 원금이 전액 보장", "투자 원금이 전액 보장 되지는\n못한다.", "투자 원금이 전액 보장 되지는\n못한다"),
    ("투자 원금의 전액 보장", "투자 원금의 전액 보장 하지도 않으며 손실이 난다", "투자 원금의 전액 보장 하지도 않으며"),
    ("이 상품은 원금 보장형", "이 상품은 원금 보장형이 아닙니다.", "이 상품은 원금 보장형이 아닙니다"),
    ("이 상품은 원금 보장형", "이 상품은 원금 보장형이 아닌 상품이다", "이 상품은 원금 보장형이 아닌"),
    ("이 상품은 원금 보장을", "이 상품은 원금 보장을 아니한다", "이 상품은 원금 보장을 아니한다"),
    ("이 상품은 원금의 보장", "이 상품은 원금의 보장이 없다.", "이 상품은 원금의 보장이 없다"),
    ("투자 원금을 전액 보장할", "투자 원금을 전액 보장할 수 없습니다.", "투자 원금을 전액 보장할 수 없습니다"),
    ("투자 원금이 전액 보장된다.", "투자 원금이 전액 보장된다. 없는 말이다", "투자 원금이 전액 보장된다."),
    ("투자 원금을 전액 보장할", "투자 원금을 전액 보장할 수 있다.", "투자 원금을 전액 보장할"),
])
def test_found_quote_is_widened_to_whole_words_and_negation(quote, description, source):
    assert check_quote(quote, description) is None
    assert find_quote(quote, description) == source


@pytest.mark.parametrize("quote, description, source", [
    ("%이며 환매수수료는 없다", "총보수는 연 1.5%이며 환매수수료는 없다", "1.5%이며 환매수수료는 없다"),
    ("만원 이상 가입할 수 있다", "최소 3,000만원 이상 가입할 수 있다", "3,000만원 이상 가입할 수 있다"),
    ("총보수가 다른 상품은 클래스", "총보수가 다른 상품은 클래스1.5이다", "총보수가 다른 상품은 클래스1.5이다"),
])
def test_widening_never_shows_part_of_a_number(quote, description, source):
    assert find_quote(quote, description) == source


def test_quote_marks_do_not_make_a_short_quote_long_enough():
    assert check_quote('"""""""""연', DESC) == "인용이 너무 짧음"
    assert check_quote("총 보 수 는 연 1.", "총보수는 연 1. 그리고") == "인용이 너무 짧음"


@pytest.mark.parametrize("quote, description, source", [
    ("원금 보장 상품", "원금 보장 상품 아님", "원금 보장 상품 아님"),
    ("원금을 보장하는 것", "원금을 보장하는 것은 아니다.", "원금을 보장하는 것은 아니다"),
    ("원금을 보장하는", "원금을 보장하는 것은 아니다.", "원금을 보장하는 것은 아니다"),
    ("원금을 보장하는", "원금을 보장하는 것이\n아닙니다.", "원금을 보장하는 것이\n아닙니다"),
    ("원금을 보장하는", "원금을 보장하는 게 아닌 상품이다", "원금을 보장하는 게 아닌"),
    ("원금을 보장하는", "원금을 보장하는 것 아님", "원금을 보장하는 것 아님"),
    ("투자 원금의 보장", "투자 원금의 보장이 안 된다.", "투자 원금의 보장이 안 된다"),
    ("투자 원금의 보장", "투자 원금의 보장이 안됩니다.", "투자 원금의 보장이 안됩니다"),
    ("투자 원금의 보장", "투자 원금의 보장이 안 됨", "투자 원금의 보장이 안 됨"),
    ("원금 보장 상품", "원금 보장 상품 안내를 참고한다", "원금 보장 상품"),
    ("원금을 보장하는", "원금을 보장하는 것으로 본다", "원금을 보장하는"),
])
def test_found_quote_includes_the_other_trailing_negations(quote, description, source):
    assert find_quote(quote, description) == source
