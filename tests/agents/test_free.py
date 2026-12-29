"""거절하는 대신 AI가 직접 답하기(agents/free.py). 거짓말은 두 번 걸러 뺀다: 자료에 없는 숫자는 코드가, 자료와 다른 말과 약속은 AI가 다시 읽고."""
import pytest

from agents.free import CHECK_SYSTEM_PROMPT, FREE_SYSTEM_PROMPT, answer_freely
from agents.llm import FakeLLM
from core.fixtures import load_terms

BETTER, LOWER = "안정성을 중요하게 보시면 2번이 더 맞습니다.", "총보수도 2번이 연 0.22%로 더 낮습니다."


def ask(product_by_id, *told, text="둘 중에 뭐가 좋아?", talk=(("고객", "노후 자금 3천만 원을 3년 맡겨요"), ("AI", "두 상품을 추천합니다."))):
    llm = FakeLLM(list(told))
    return answer_freely(text, [product_by_id["F-003"], product_by_id["F-002"]], "1번이 2번보다 더 위험합니다.", list(talk), "안정추구형", load_terms(), llm), llm


def test_the_answer_goes_out_when_nothing_is_wrong(product_by_id):
    got, llm = ask(product_by_id, {"sentences": [BETTER, LOWER]}, {"wrong": []})
    assert got == f"{BETTER} {LOWER}"
    first, check = llm.calls
    for part in (product_by_id["F-003"].description, product_by_id["F-002"].description, "1번이 2번보다 더 위험합니다.", "고객: 노후 자금 3천만 원을 3년 맡겨요", "안정추구형", "둘 중에 뭐가 좋아?"):
        assert part in first["user"]
    assert (first["system"], check["system"]) == (FREE_SYSTEM_PROMPT, CHECK_SYSTEM_PROMPT) and f"2. {LOWER}" in check["user"]


@pytest.mark.parametrize("lie", ["지난 1년 수익률은 4.7%였습니다.", "2번은 7등급이라 가장 안전합니다.", "가입자가 8만 명이 넘습니다."])
def test_a_number_that_is_nowhere_in_the_data_is_left_out(product_by_id, lie):
    assert ask(product_by_id, {"sentences": [lie, BETTER]}, {"wrong": []})[0] == BETTER


def test_numbers_of_the_customer_and_the_products_may_be_said(product_by_id):
    said = "3천만 원을 3년 맡기신다면 1번의 권장 투자 기간인 2년보다 깁니다."
    assert ask(product_by_id, {"sentences": [said]}, {"wrong": []})[0] == said


def test_a_sentence_that_the_second_reading_calls_a_lie_is_left_out(product_by_id):
    got, _ = ask(product_by_id, {"sentences": ["원금은 꼭 지켜집니다.", BETTER]}, {"wrong": [1]})
    assert got == BETTER


@pytest.mark.parametrize("told", [[{"sentences": ["원금은 꼭 지켜집니다."]}, {"wrong": [1]}], [{"sentences": ["수익률은 9.9%입니다."]}], [{"sentences": []}], ["not json"], [{"sentences": [BETTER]}, "not json"]])
def test_nothing_is_said_when_nothing_true_is_left(product_by_id, told):
    """다시 읽는 일이 안 되면 확인하지 못한 것이라 내보내지 않는다."""
    assert ask(product_by_id, *told)[0] is None


def test_it_works_before_any_recommendation():
    llm = FakeLLM([{"sentences": ["안녕하세요."]}, {"wrong": []}])
    assert answer_freely("안녕", [], "", [], None, [], llm) == "안녕하세요." and "추천한 상품이 아직 없다" in llm.calls[0]["user"]


def test_fixed_facts_are_shown_even_when_the_customer_does_not_name_them(product_by_id):
    """"은행이 망해도 돌려받아?"에 AI가 기억하던 옛 한도 5,000만 원을 말했다."""
    _, llm = ask(product_by_id, {"sentences": [BETTER]}, {"wrong": []}, text="회사 망하면 내돈 어떡해")
    for call in llm.calls:   # 다시 읽는 AI도 같은 사실을 보고 거짓말을 가린다
        assert "1인당 1억 원까지" in call["user"] and "1등급" in call["user"] and "펀드 재산" in call["user"]


def test_vouching_for_a_product_is_a_lie_when_it_is_not_written():
    """"이거 사기 아니지"에 "정식으로 판매되는 상품이므로 사기가 아닙니다"라고 답했다."""
    assert "사기" in FREE_SYSTEM_PROMPT and "사기" in CHECK_SYSTEM_PROMPT


def test_it_says_it_is_an_ai():
    """"사람이에요 로봇이에요?"에 "금융상품 상담원입니다"라고만 답했다."""
    assert "인공지능 상담원" in FREE_SYSTEM_PROMPT and "소개" in CHECK_SYSTEM_PROMPT


def test_a_product_is_recommended_only_when_asked():
    assert "물었을 때만" in FREE_SYSTEM_PROMPT


def test_the_model_is_told_to_help_without_lying():
    for words in ("거절하지 말고", "지어내지 마세요", "적혀 있지 않다고", "약속하지 마세요"):
        assert words in FREE_SYSTEM_PROMPT
