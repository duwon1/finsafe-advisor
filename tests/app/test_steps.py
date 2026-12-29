"""검사 과정을 고객이 읽는 말로 옮기는 함수(app/steps.py)."""
import pytest

from app import steps as s
from core.decision_log import STEP_RETRIEVE, LogEntry
from app.steps import step_view


@pytest.mark.parametrize("entry, title, words", [
    (LogEntry(step="위험 성향 확인", result="안정형"), "투자성향", ["안정형"]),
    (LogEntry(step="위험 성향 확인", result="진단 없음"), "투자성향", ["진단 없음"]),
    (LogEntry(step="조건 추출", result="조건 2개", detail={"conditions": {
        "purpose": None, "period_months": 36, "amount_won": 30000000, "product_type": "채권형", "risk_preference": None}}),
     "원하는 조건", ["3년", "3,000만 원", "채권형"]),
    (LogEntry(step="조건 추출", result="조건 0개", detail={"conditions": {"purpose": None}}), "원하는 조건", ["입력한 조건 없음"]),
    (LogEntry(step="적합성 검사", result="허용 3건, 제외 9건", basis="금융소비자보호법 제17조 제3항"),
     "위험등급 확인", ["3건", "9건"]),
    (LogEntry(step="꼭 원하는 것", result="원금 보장"), "꼭 필요한 조건", ["원금 보장"]),
])
def test_each_step_is_told_in_plain_words(entry, title, words):
    view = s.step_view(entry, {})
    assert view["title"] == title and all(word in view["text"] for word in words) and view["note"] == entry.basis


def test_checks_keep_what_was_said_first_and_what_went_out():
    checks = [{"before": "원금 걱정 없어요", "after": "손실이 날 수 있다.", "why": "손실이 날 수 있음", "shown": "원문", "quote": "x", "verdict": "틀림"}]
    view = s.step_view(LogEntry(step="스스로 검사", result="원문 1건", detail={"product_id": "F-001", "checks": checks}), {"F-001": "가상 MMF"})
    assert view["text"] == "가상 MMF"
    assert view["checks"] == [{"before": "원금 걱정 없어요", "after": "손실이 날 수 있다.", "why": "손실이 날 수 있음", "shown": "원문"}]


@pytest.mark.parametrize("where, words", [
    ("상품 정보", "상품 정보에서 찾음"), ("금융 상식", "금융 상식을 묻는 질문"), ("추천한 까닭", "조건에 맞는 점을 보여 줌"), ("없음", "상품 정보에 없음"),
    ("답할 수 없음", "상품 정보로 답할 수 없는 질문"), ("어느 상품인지 모름", "어느 상품인지 다시 확인"), ("못 읽음", "AI의 답을 읽지 못함"),
    ("일반 상식", "일반 금융 상식으로 답함"), ("공공기관 글", "공공기관 글에서 찾음"), ("AI 의견", "AI가 자료를 보고 의견을 말함")])
def test_an_answer_says_where_it_was_found(where, words):
    view = s.step_view(LogEntry(step="질문에 답하기", result=where, detail={"question": "q", "dropped": 0, "lines": []}), {})
    assert (view["title"], view["text"], view["note"], view["checks"]) == ("답변", words, None, [])


def test_sentences_left_out_are_not_hidden():
    for step in ("질문에 답하기", "상품 견주기"):
        view = s.step_view(LogEntry(step=step, result="상품 정보", detail={"products": ["F-001"], "dropped": 2, "lines": {}}), {"F-001": "한빛 MMF"})
        assert view["note"] == "근거를 찾지 못한 문장 2개는 제외했습니다."


def test_products_are_told_by_name():
    names = {"F-001": "한빛 MMF", "F-002": "누리 채권"}
    picked = s.step_view(LogEntry(step="추천 선택", result="추천 2건", detail={"recommended": ["F-002", "F-001"]}), names)
    assert (picked["title"], picked["text"]) == ("AI 추천", "누리 채권, 한빛 MMF")
    assert s.step_view(LogEntry(step="추천 선택", result="오류"), names)["text"] == "오류"
    assert s.step_view(LogEntry(step="상품 견주기", result="2개", detail={"products": ["F-001", "F-002"], "dropped": 0}), names)["text"] == "한빛 MMF, 누리 채권"
    assert s.step_view(LogEntry(step="주의 문장", result="2개", detail={"product_id": "F-001"}), names)["text"] == "한빛 MMF: 2개"


def test_the_understanding_check_tells_the_result():
    view = s.step_view(LogEntry(step="이해 확인", result="다시 설명함", detail={"product_id": "F-001"}), {"F-001": "한빛 MMF"})
    assert (view["title"], view["text"]) == ("손실 위험 확인", "다시 설명함")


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
    assert view["title"] == "상품 검색" and view["text"] == "7,404개 중 10개 찾음"
    assert "찾은 10개 중 9개가 요청하신 상품 종류와 위험 정도에 맞습니다" in view["note"]


def test_search_step_without_stated_conditions_only_tells_the_order():
    entry = LogEntry(step=STEP_RETRIEVE, result="후보 2건", detail={"searched": 12, "shortlist": ["a", "b"], "matched": [0, 0],
                                                                "product_type": None, "risk_preference": None})
    assert "맞는 것은" not in step_view(entry, {})["note"]


def test_search_step_after_an_error_keeps_the_result():
    assert step_view(LogEntry(step=STEP_RETRIEVE, result="오류", detail={"reason": "꺼짐"}), {})["text"] == "오류"
