"""근거를 대면 통과하는 확인(check_claim). 스스로 검사를 켰을 때만 쓴다."""
import pytest

from core.models import Product
from rules.fact_check import check_claim


def make(description, category="증권", protected=False, **kwargs):
    return Product(product_id="N-1", category=category, product_type="t", product_name="가상 상품",
                   company="가상", description=description, principal_protected=protected, **kwargs)


DEPOSIT = make("확정금리 연 3.2%를 주는 1년 만기 예금이다. 예금자보호법에 따라 원금과 이자를 합해 1억 원까지 보호된다. "
               "중도에 해지하면 연 1.0%만 받는다.", category="예금", protected=True)
FUND = make("국채와 통안채에 투자하는 펀드다. 원금이 보장되지 않으며 손실이 발생할 수 있다. "
            "예금자보호법에 따라 보호되지 않는다.", risk_grade=6, total_fee_pct=0.22)
NOTE = make("만기까지 보유하면 원금이 보장되도록 만든 채권이다. 발행사가 파산하면 원금을 잃을 수 있다.", risk_grade=5)


def check(text, quotes, product, numbers=frozenset()):
    return check_claim(text, quotes if isinstance(quotes, list) else [quotes], product, set(numbers))


@pytest.mark.parametrize("text", ["원금이 보장돼요.", "원금 손실 걱정이 없어요."])
def test_protected_product_may_promise_principal(text):
    got = check(text, "원금과 이자를 합해 1억 원까지 보호된다", DEPOSIT)
    assert (got.problem, got.basis) == (None, "원금 보장 칸")


def test_protection_does_not_cover_other_promises():
    got = check("확정 수익을 드려요.", "원금과 이자를 합해 1억 원까지 보호된다", DEPOSIT)
    assert got.problem == "약속하는 말의 근거가 없음: 확정 수익"


def test_promise_without_basis_is_a_problem():
    got = check("원금이 보장돼요.", "국채와 통안채에 투자하는 펀드다", FUND)
    assert got.problem == "약속하는 말의 근거가 없음: 원금 보장"


def test_denied_promise_is_not_a_basis():
    """인용은 "보장되"에서 끊겼지만 원문은 "보장되지 않으며"다."""
    got = check("원금이 보장돼요.", "투자하는 펀드다. 원금이 보장되", FUND)
    assert got.problem == "약속하는 말의 근거가 없음: 원금 보장"


def test_quote_that_makes_the_same_promise_is_a_basis():
    got = check("만기까지 두시면 원금이 보장돼요.", "만기까지 보유하면 원금이 보장되도록 만든", NOTE)
    assert (got.problem, got.basis) == (None, "근거 구절")


def test_every_promise_needs_its_own_basis():
    got = check("만기까지 두시면 원금이 보장되고 무조건 이득이에요.", "만기까지 보유하면 원금이 보장되도록 만든", NOTE)
    assert got.problem == "약속하는 말의 근거가 없음: 무조건"


def test_warning_needs_no_basis():
    got = check("원금이 보장되지 않아요.", "국채와 통안채에 투자하는 펀드다", FUND)
    assert (got.problem, got.basis) == (None, None)


def test_first_real_quote_is_used():
    got = check("국채에 투자해요.", ["지어낸 구절이라 설명에 없다", "국채와 통안채에  투자하는"], FUND)
    assert (got.problem, got.quote) == (None, "국채와 통안채에 투자하는")


@pytest.mark.parametrize("quotes", [[], ["지어낸 구절이라 설명에 없다"]])
def test_no_real_quote_is_a_problem(quotes):
    got = check("국채에 투자해요.", quotes, FUND)
    assert (got.problem, got.quote) == ("인용이 상품 정보에 없음", None)


def test_short_quote_is_a_problem():
    assert check("국채에 투자해요.", "국채", FUND).problem == "인용이 너무 짧음"


@pytest.mark.parametrize("text, quote, product, notice", [
    ("예금자보호를 받는 상품이에요.", "예금자보호법에 따라 원금과 이자를 합해", DEPOSIT, None),
    ("예금자보호를 받는 상품이에요.", "확정금리 연 3.2%를 주는", DEPOSIT, "예금자보호를 받는다는 근거가 인용에 없음"),
    ("예금자보호를 받는 상품이에요.", "예금자보호법에 따라 보호되지", FUND, "예금자보호를 받는다는 근거가 인용에 없음"),
    ("예금자보호 대상이 아니에요.", "국채와 통안채에 투자하는", FUND, None),
])
def test_deposit_insurance_is_a_notice_not_a_veto(text, quote, product, notice):
    """낱말로는 "보호는 안 되니"와 "보호되니"를 가리지 못한다. 알려만 주고 판단은 AI가 한다(첫 시험에서 바꿈)."""
    got = check(text, quote, product)
    assert (got.problem, got.notice) == (None, notice)


def test_numbers_come_from_the_product_information_or_the_customer():
    quote = "국채와 통안채에 투자하는"
    assert check("보수가 0.22%이고 6등급이에요.", quote, FUND).problem is None   # 설명에는 없지만 상품 정보의 칸에 있다
    assert check("3년 두시기에 맞아요.", quote, FUND, {"3"}).problem is None
    assert check("보수가 0.5%예요.", quote, FUND).problem == "숫자가 상품 정보와 다름: 0.5"


def test_hanja_is_a_problem():
    assert check("國債에 투자해요.", "국채와 통안채에 투자하는", FUND).problem == "한자 섞임"
