"""근거를 대면 통과하는 확인(check_claim). 스스로 검사를 켰을 때만 쓴다."""
import pytest

from core.models import Product
from rules.fact_check import check_claim, quote_to_show


def make(description, **kwargs):
    return Product(product_id="N-1", category="증권", product_type="t", product_name="가상 상품",
                   company="가상", description=description, **kwargs)


FUND = make("국채와 통안채에 투자하는 펀드다. 원금이 보장되지 않으며 손실이 발생할 수 있다. "
            "예금자보호법에 따라 보호되지 않는다.", risk_grade=6, total_fee_pct=0.22)


def check(text, quotes, product, numbers=frozenset()):
    return check_claim(text, quotes if isinstance(quotes, list) else [quotes], product, set(numbers))


@pytest.mark.parametrize("text", ["원금이 보장돼요.", "무조건 이득이에요.", "예금자보호를 받는 상품이에요."])
def test_code_does_not_guess_what_a_sentence_means(text):
    """뜻이 맞는지는 판단 모델이 본다. 낱말로 막지 않는다(2026-12-24, 작성자 결정)."""
    assert check(text, "국채와 통안채에 투자하는", FUND).problem is None


def test_first_real_quote_is_used():
    got = check("국채에 투자해요.", ["지어낸 구절이라 설명에 없다", "국채와 통안채에  투자하는"], FUND)
    assert (got.problem, got.quote) == (None, "국채와 통안채에 투자하는 펀드다.")


@pytest.mark.parametrize("quotes", [[], ["지어낸 구절이라 설명에 없다"]])
def test_no_real_quote_is_a_problem(quotes):
    got = check("국채에 투자해요.", quotes, FUND)
    assert (got.problem, got.quote) == ("인용이 상품 정보에 없음", None)


def test_short_quote_is_a_problem():
    assert check("국채에 투자해요.", "국채", FUND).problem == "인용이 너무 짧음"


def test_numbers_come_from_the_product_information_or_the_customer():
    quote = "국채와 통안채에 투자하는"
    assert check("보수가 0.22%이고 6등급이에요.", quote, FUND).problem is None   # 설명에는 없지만 상품 정보의 칸에 있다
    assert check("3년 두시기에 맞아요.", quote, FUND, {"3"}).problem is None
    assert check("보수가 0.5%예요.", quote, FUND).problem == "숫자가 상품 정보와 다름: 0.5"


def test_hanja_is_a_problem():
    assert check("國債에 투자해요.", "국채와 통안채에 투자하는", FUND).problem == "한자 섞임"


@pytest.mark.parametrize("description, quote, shown", [
    ("환헤지를 하지 않는다. 언제든 판다.", "환헤지를 하지", "환헤지를 하지 않는다."),                       # 첫 마침표까지 넓힌다
    ("연 1.5%를 주며 나머지는 없다. 끝이다.", "나머지는 없다", "연 1.5%를 주며 나머지는 없다."),
    ("보수는 연 1.5%이며 수수료는 없다.", "보수는 연 1", None),                                         # 숫자를 자른 구절은 없는 것으로 친다
    ("보수는 연 0.\n22%이며 수수료는 없다. 끝이다.", "보수는 연", "보수는 연 0. 22%이며 수수료는 없다."),   # 줄이 바뀌며 갈라진 숫자의 점은 문장 끝이 아니다
    ("국채와 통안채에 투자하는", "국채와통안채에 투자", "국채와 통안채에 투자하는"),                        # 마침표가 없으면 끝까지
    ("투자원금의 손\n실이 발생할 수 있습니다. 끝이다.", "투자원금의 손실이 발생할", "투자원금의 손실이 발생할 수 있습니다."),   # 끊긴 낱말은 AI가 이은 대로
])
def test_a_quote_is_shown_to_the_end_of_its_sentence(description, quote, shown):
    assert quote_to_show(quote, description, short=True) == shown


@pytest.mark.parametrize("product_id, quote, shown", [
    ("F-002", "손실이 발생할 수 있다", "원금이 보장되지 않으며, 금리가 오르면 채권 가격이 내려 손실이 발생할 수 있다."),
    ("F-002", "0.22%이며 환매수수료는 없다", "총보수는 연 0.22%이며 환매수수료는 없다."),   # 소수점은 문장의 끝이 아니다
    ("F-002", "6등급(매우 낮은 위험)", "투자위험등급 6등급(매우 낮은 위험)."),                 # 글의 첫 문장
])
def test_a_quote_is_shown_from_the_start_of_its_sentence(product_by_id, product_id, quote, shown):
    """앞이 잘리면 "언제"나 "무엇이"가 빠진다."""
    assert quote_to_show(quote, product_by_id[product_id].description) == shown


def test_the_words_before_are_joined_into_one_line():
    description = "국채에 투자한다. 금리가\n오르면 투자원금의 손실이 발생할 수 있다."
    assert quote_to_show("투자원금의 손실이 발생할 수 있다", description) == "금리가 오르면 투자원금의 손실이 발생할 수 있다."


def test_a_table_before_the_quote_is_not_dragged_in():
    description = "가나다 " * 100 + "투자원금의 손실이 발생할 수 있다."
    assert quote_to_show("투자원금의 손실이 발생할 수 있다", description) == "투자원금의 손실이 발생할 수 있다."


def test_a_table_without_a_full_stop_is_not_dragged_in():
    description = "환매수수료 없음 " + "가나다 " * 100 + "끝."
    assert quote_to_show("환매수수료 없음", description, short=True) == "환매수수료 없음"


def test_short_quotes_are_no_evidence_but_may_be_shown():
    assert quote_to_show("환급금이 없", "만기가 없다. 환급금이 없다.") is None
    assert quote_to_show("환급금이 없", "만기가 없다. 환급금이 없다.", short=True) == "환급금이 없다."


def test_words_changed_by_the_model_are_not_a_quote():
    fund = make("이 투자신탁은 투자원금의 손\n실이 발생할 수 있습니다.")
    assert check("손실이 날 수 있어요.", "투자원금의 손해가 발생할 수 있습니다.", fund).problem == "인용이 상품 정보에 없음"


def test_a_number_cut_by_a_line_break_is_known():
    fund = make("국채에 투자한다. 총보수는 연 0.\n22%이며 수수료는 없다.")
    assert check("보수가 0.22%예요.", "총보수는 연 0.22%이며 수수료는 없다", fund).problem is None
