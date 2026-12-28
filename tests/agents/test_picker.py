"""상품을 번호로 고르기(agents/picker.py). 학습할 때와 글이 한 글자라도 다르면 배운 대로 고르지 못한다."""
import hashlib

import pytest

from agents.llm import FakeLLM, LLMOutputError
from agents.picker import PICK_LIMIT, PICK_SYSTEM_PROMPT, pick, pick_prompt
from finetune import pick as training

QUESTION = "노후 자금 3천만 원을 3년 맡기고 싶어요"
TRAINED = """고객 투자성향: 안정형
고객 질문: 노후 자금 3천만 원을 3년 맡기고 싶어요

후보 상품:
1번 상품
  이름: 가상 새봄 든든 건강보험
  위험등급: 해당 없음
  설명: 보장성 보험. 암, 뇌혈관질환, 심장질환 진단 시 진단금을 지급한다. 암
2번 상품
  이름: 가상 한빛 개인 MMF
  위험등급: 6
  설명: 투자위험등급 6등급(매우 낮은 위험). 잔존 만기가 짧은 국채, 통안채,"""   # 학습 자료를 만든 코드(7f330d0)가 낸 글


def test_the_words_are_the_ones_it_was_trained_with(product_by_id):
    shown = [product_by_id["F-012"], product_by_id["F-001"]]
    assert pick_prompt(QUESTION, "안정형", shown, 40) == TRAINED
    assert hashlib.sha256(PICK_SYSTEM_PROMPT.encode()).hexdigest() == "e838e525914e052ea963814300551fd4f172aee9d900a09a803486e7e04ae346"
    item = training.PickItem(item_id="x", question=QUESTION, risk_type="안정형", gold_ids=[], shown_ids=["F-012", "F-001"])
    assert training.pick_prompt(item, product_by_id, 40) == TRAINED and training.PICK_SYSTEM_PROMPT == PICK_SYSTEM_PROMPT


def choose(answer, customer_by_id, product_by_id):
    llm = FakeLLM([answer])
    return pick(customer_by_id["C-A"], QUESTION, [product_by_id["F-001"], product_by_id["F-002"]], llm), llm


def test_numbers_become_products(customer_by_id, product_by_id):
    ids, llm = choose({"picks": [2, 1]}, customer_by_id, product_by_id)
    assert ids == ["F-002", "F-001"] and PICK_LIMIT == 300
    assert llm.calls[0]["system"] == PICK_SYSTEM_PROMPT and "고객 투자성향: 안정형" in llm.calls[0]["user"]


def test_a_number_that_does_not_exist_or_comes_twice_is_left_out(customer_by_id, product_by_id):
    assert choose({"picks": [2, 2, 99, 0]}, customer_by_id, product_by_id)[0] == ["F-002"]


def test_only_numbers_that_do_not_exist_is_an_unreadable_answer(customer_by_id, product_by_id):
    with pytest.raises(LLMOutputError):
        choose({"picks": [99]}, customer_by_id, product_by_id)


def test_nothing_picked_is_an_answer_too(customer_by_id, product_by_id):
    assert choose({"picks": []}, customer_by_id, product_by_id)[0] == []


def test_the_picker_reads_the_same_words_with_or_without_the_other_fields(products):
    """고르는 모델은 이 글로 학습했다. 칸이 늘어도 글이 같아야 다시 학습하지 않는다."""
    more = [p.model_copy(update={"details": {"만기": "3년", "지난 수익률": "5.1%"}}) for p in products]
    assert pick_prompt("추천해 주세요", "안정형", more) == pick_prompt("추천해 주세요", "안정형", products)
