"""상품 설명의 문장 끝만 존댓말로 바꾸는 규칙(rules/polite.py). 나머지 글자는 건드리지 않는다."""
import re

import pytest

from core.fixtures import load_products
from rules.polite import polite


@pytest.mark.parametrize("plain, said", [
    ("손실이 발생할 수 있다.", "손실이 발생할 수 있습니다."), ("환매수수료는 없다.", "환매수수료는 없습니다."), ("환매수수료로 낸다.", "환매수수료로 냅니다."),
    ("손실이 커진다.", "손실이 커집니다."), ("환헤지를 하지 않는다.", "환헤지를 하지 않습니다."), ("보수가 따로 든다.", "보수가 따로 듭니다."),
    ("10만 원이다.", "10만 원입니다."), ("연 1.48%다.", "연 1.48%입니다."), ("(보수 제외)다.", "(보수 제외)입니다."), ("자산배분 펀드다.", "자산배분 펀드입니다."),
    ("보호 대상이 아니다.", "보호 대상이 아닙니다."), ("실제 수익과 다르다.", "실제 수익과 다릅니다."), ("손실 폭이 크다.", "손실 폭이 큽니다."), ("손실이 났다.", "손실이 났습니다."),
    ("두 상품의 금리 차이다.", "두 상품의 금리 차이입니다."),
])
def test_only_the_ending_changes(plain, said):
    assert polite(plain) == said


@pytest.mark.parametrize("text", ["이미 존댓말입니다.", "권해 드려요.", "투자위험등급 6등급(매우 낮은 위험).", "원금이 보장되지 않는다고 적혀 있어요.", "0.22%", ""])
def test_the_rest_is_left_alone(text):
    assert polite(text) == text


def test_every_sentence_of_a_long_text():
    assert polite("채권에 투자한다. 보수는 연 0.22%다. 손실이 날 수 있다.") == "채권에 투자합니다. 보수는 연 0.22%입니다. 손실이 날 수 있습니다."


@pytest.mark.parametrize("product", load_products(), ids=lambda p: p.product_id)
def test_words_and_numbers_of_the_product_stay(product):
    said = polite(product.description)
    assert not re.search(r"(?<!니)다\.(?:\s|$)", said) and re.findall(r"[\d.,]+\d", said) == re.findall(r"[\d.,]+\d", product.description)
    assert len(said.split()) == len(product.description.split())
