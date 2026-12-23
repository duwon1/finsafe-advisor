"""상품마다 늘 보여 주는 주의 문장(rules/caution.py). AI가 고르지 않는다."""
import json
import re

import pytest

from core.fixtures import FIXTURES_DIR, load_products
from core.models import Product
from rules.caution import NOT_PROTECTED, cautions

UNSEEN = json.loads((FIXTURES_DIR / "unseen_products.json").read_text(encoding="utf-8"))
ALL = load_products() + [Product(**{k: v for k, v in p.items() if k in Product.model_fields}) for part in UNSEEN.values() for p in part["products"]]
BY_ID = {p.product_id: p for p in ALL}


@pytest.mark.parametrize("product", ALL, ids=lambda p: p.product_id)
def test_every_caution_is_a_whole_sentence_of_the_description(product):
    assert all(text == NOT_PROTECTED or (text in product.description and text.endswith(".")) for text in cautions(product))


@pytest.mark.parametrize("product", [p for p in ALL if not p.principal_protected and p.product_id != "F-012"], ids=lambda p: p.product_id)
def test_products_that_can_lose_money_always_say_so(product):
    assert re.search("손실|손해|잃|원금보다|보험료보다|적게 받|받지 못|돌려받지|보호되지|보장되지", " ".join(cautions(product)))


@pytest.mark.parametrize("product_id, words", [
    ("F-001", ["투자원금의 손실"]), ("F-003", ["환매수수료로 낸다", "손실 폭이 클 수 있다"]), ("F-012", ["환급금이 없는", "50%만 지급한다"]),
    ("N-01", ["연 0.5%의 중도해지 이율", "돌려받지 못할 수 있습니다"]), ("N-04", ["환율이 내려가면", "보호되지 않습니다", "연 0.3%의 이율만"]),
    ("N-08", ["돌려받지 못할 수 있습니다"]), ("N-11", ["전부 잃을 수", "보호 대상이 아닙니다", "만기 전에는"]), ("M-03", ["대상은 아닙니다", "우대 이자는 사라지고"]),
])
def test_what_is_picked(product_id, words):
    text = " ".join(cautions(BY_ID[product_id]))
    assert all(word in text for word in words)


def test_plain_good_points_are_not_cautions():
    text = " ".join(cautions(BY_ID["F-002"]))
    assert "환매수수료는 없다" not in text and "국채와 통안채에 투자한다" not in text


def test_silent_description_falls_back_to_the_product_field():
    made = Product(product_id="X", category="증권", product_type="펀드", product_name="가상", company="", description="주식에 투자한다.")
    assert cautions(made) == [NOT_PROTECTED]
    assert cautions(made.model_copy(update={"principal_protected": True})) == []


def fund(description):
    return Product(product_id="X-1", category="증권", product_type="채권형", product_name="가상 줄바꿈 펀드", company="", risk_grade=5, description=description)


def test_words_cut_out_of_a_table_are_not_shown():
    """실제 설명에는 표에서 뽑혀 문장이 아닌 토막이 섞여 있다."""
    assert cautions(fund("투자원금의 손실이 발생할 수 있습니다.\n환매수수료로 정한 금액")) == [NOT_PROTECTED, "투자원금의 손실이 발생할 수 있습니다."]


@pytest.mark.parametrize("text", ["보수는 바뀔 수 있습니다.", "환율 변동에 따른 손실을 줄이기 위해 환헤지를 합니다.", "원금 상환 일정은 바뀔 수 있습니다."])
def test_a_product_without_protection_always_says_so_first(text):
    """설명의 낱말로 짐작하지 않는다. "손실"이라는 말이 있어도 원금을 잃을 수 있다는 말은 아닐 수 있다."""
    assert cautions(fund(text)) == [NOT_PROTECTED, text]


def test_a_noun_ending_with_a_point_is_a_whole_sentence():
    text = "중도해지하면 약정 이자를 받지 못함."
    assert cautions(fund(text).model_copy(update={"principal_protected": True})) == [text]


def test_a_sentence_over_two_lines_is_one_caution():
    text = "이 투자신탁은 원금을 보장하지 않으므로 투자한 금액의 일부나 전부에서 손\n실이 발생할 수 있습니다."
    assert cautions(fund(text)) == [NOT_PROTECTED, text]


def test_a_word_cut_at_the_end_of_a_line_is_still_found():
    text = "이 투자신탁은 실적에 따라 수익이나 손\n실이 생깁니다."
    assert cautions(fund(text)) == [NOT_PROTECTED, text]

