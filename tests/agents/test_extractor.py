from agents.extractor import (
    EXTRACT_SYSTEM_PROMPT,
    FOLLOW_UP_MESSAGE,
    condition_numbers,
    extract_conditions,
    needs_more_info,
)
from agents.llm import FakeLLM
from core.models import Conditions
from eval.condition_check import load_cases


def test_extract_conditions_sends_question_and_returns_conditions():
    llm = FakeLLM([{"purpose": "노후 자금", "period_months": 36, "amount_won": 30000000}])
    result = extract_conditions("퇴직금 3천만 원을 3년 굴리고 싶어요", llm)
    assert result == Conditions(purpose="노후 자금", period_months=36, amount_won=30000000)
    assert "퇴직금 3천만 원을 3년 굴리고 싶어요" in llm.calls[0]["user"]
    assert llm.calls[0]["system"] == EXTRACT_SYSTEM_PROMPT
    assert llm.calls[0]["schema"] is Conditions


def test_needs_more_info_only_when_all_missing():
    assert needs_more_info(Conditions())
    assert not needs_more_info(Conditions(period_months=12))


def test_condition_numbers():
    numbers = condition_numbers("3천만 원을 3년", Conditions(period_months=36, amount_won=30000000))
    assert numbers == {"3", "36", "30000000", "3000"}


def test_condition_numbers_skips_missing_and_indivisible_values():
    assert condition_numbers("", Conditions(period_months=18, amount_won=15000)) == {"18", "15000"}
    assert condition_numbers("", Conditions()) == set()


def test_follow_up_message_text():
    assert FOLLOW_UP_MESSAGE == "추천을 위해 투자 목적, 투자 기간, 투자 금액 중 아시는 것을 알려 주세요."


def test_new_conditions_alone_do_not_skip_the_follow_up():
    assert needs_more_info(Conditions(product_type="주식형", risk_preference="높게")) is True


def test_prompt_names_the_new_fields_and_all_product_types():
    for word in ["product_type", "risk_preference", "퇴직연금", "주식형", "재간접", "채권형", "단기금융", "파생형"]:
        assert word in EXTRACT_SYSTEM_PROMPT


def test_prompt_tells_not_to_guess_risk_preference():
    # 투자성향 이름, 상품 종류, 투자 기간에서 위험 선호를 짐작하던 실제 오답 3개를 막는 문장
    assert "직접 말했을 때만" in EXTRACT_SYSTEM_PROMPT
    assert "짐작하지 말고 null" in EXTRACT_SYSTEM_PROMPT


def test_prompt_excludes_rejected_or_already_held_product_types():
    assert "싫다고 하거나 이미 가지고 있다고 하거나" in EXTRACT_SYSTEM_PROMPT
    assert "원하는 종류가 아니니 쓰지 마세요" in EXTRACT_SYSTEM_PROMPT


def test_prompt_reads_safety_with_high_return_as_low():
    assert "안전과 높은 수익을 함께 말하면 \"낮게\"로 쓰세요" in EXTRACT_SYSTEM_PROMPT


def test_prompt_does_not_copy_the_check_questions():
    for case in load_cases():
        for sentence in case.question.replace("?", ".").replace(",", ".").split("."):
            assert len(sentence.strip()) < 5 or sentence.strip() not in EXTRACT_SYSTEM_PROMPT
