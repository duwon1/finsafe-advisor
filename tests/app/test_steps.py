"""검사 과정을 고객이 읽는 말로 옮기는 함수(app/steps.py)."""
import pytest

from app import steps as s
from app.decision_log import STEP_RETRIEVE, STEP_SELF_CHECK, LogEntry
from app.steps import step_view


@pytest.mark.parametrize("entry, title, words", [
    (LogEntry(step="위험 성향 확인", result="안정형"), "투자성향", ["안정형"]),
    (LogEntry(step="위험 성향 확인", result="진단 없음"), "투자성향", ["진단 없음"]),
    (LogEntry(step="조건 추출", result="조건 2개", detail={"conditions": {
        "purpose": None, "period_months": 36, "amount_won": 30000000, "product_type": "채권형", "risk_preference": None}}),
     "읽은 조건", ["3년", "3,000만 원", "채권형"]),
    (LogEntry(step="조건 추출", result="조건 0개", detail={"conditions": {"purpose": None}}), "읽은 조건", ["읽은 조건 없음"]),
    (LogEntry(step="적합성 검사", result="허용 3건, 제외 9건", basis="금융소비자보호법 제17조 제3항"),
     "투자성향에 맞는 등급만 남김", ["3건", "9건"]),
    (LogEntry(step="꼭 원하는 것", result="원금 보장"), "꼭 원하는 것", ["원금 보장"]),
])
def test_each_step_is_told_in_plain_words(entry, title, words):
    view = s.step_view(entry, {})
    assert view["title"] == title and all(word in view["text"] for word in words) and view["note"] == entry.basis


def test_checks_keep_what_was_said_first_and_what_went_out():
    checks = [{"before": "원금 걱정 없어요", "after": "손실이 날 수 있다.", "why": "손실이 날 수 있음", "shown": "원문", "quote": "x", "verdict": "틀림"}]
    view = s.step_view(LogEntry(step="스스로 검사", result="원문 1건", detail={"product_id": "F-001", "checks": checks}), {"F-001": "가상 MMF"})
    assert view["text"] == "가상 MMF"
    assert view["checks"] == [{"before": "원금 걱정 없어요", "after": "손실이 날 수 있다.", "why": "손실이 날 수 있음", "shown": "원문"}]


def test_answer_not_found_says_so():
    view = s.step_view(LogEntry(step="질문에 답하기", result="정보에 없음", detail={"product_id": "F-001", "checks": []}), {"F-001": "가상 MMF"})
    assert view["checks"] == [] and view["note"] == s.NOT_IN_PRODUCT


@pytest.mark.parametrize("months, text", [(36, "3년"), (6, "6개월"), (18, "1년 6개월")])
def test_period(months, text):
    assert s.period(months) == text


@pytest.mark.parametrize("won, text", [(30000000, "3,000만 원"), (150000000, "1억 5,000만 원"), (100000000, "1억 원"), (5500, "5,500원")])
def test_money(won, text):
    assert s.money(won) == text


def test_search_step_says_how_many_were_searched_and_found():
    entry = LogEntry(step=STEP_RETRIEVE, result="후보 10건", detail={"searched": 7404, "shortlist": list("abcdefghij"), "matched": [2] * 9 + [1],
                                                                 "product_type": "주식형", "risk_preference": "높게"})
    view = step_view(entry, {})
    assert view["title"] == "상품 검색 (RAG)" and view["text"] == "7,404개에서 10개를 찾음"
    assert "찾은 10개 가운데 말씀하신 상품 종류와 위험 정도에 맞는 것은 9개" in view["note"]


def test_search_step_without_stated_conditions_only_tells_the_order():
    entry = LogEntry(step=STEP_RETRIEVE, result="후보 2건", detail={"searched": 12, "shortlist": ["a", "b"], "matched": [0, 0],
                                                                "product_type": None, "risk_preference": None})
    assert "맞는 것은" not in step_view(entry, {})["note"]


def test_search_step_after_an_error_keeps_the_result():
    assert step_view(LogEntry(step=STEP_RETRIEVE, result="오류", detail={"reason": "꺼짐"}), {})["text"] == "오류"


def test_original_sentences_in_the_check_are_put_back_on_one_line():
    check = {"before": "안전해요.", "after": "손\n실이 난다.", "why": "다름", "shown": "원문"}
    view = step_view(LogEntry(step=STEP_SELF_CHECK, result="원문 1건", detail={"product_id": "A", "checks": [check]}), {"A": "가"}, lambda t: t.replace("\n", ""))
    assert view["checks"][0]["after"] == "손실이 난다."

