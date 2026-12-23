"""화면을 그리는 함수(app/ui.py). 사람이 보는 글이 맞는지, 검사 전 문장이 고객 쪽에 새지 않는지 본다."""
import gc

import pytest

pytest.importorskip("gradio")

from app import ui  # noqa: E402
from app.chat import Card, Message  # noqa: E402
from app.decision_log import LogEntry  # noqa: E402
from core.models import NeedCheck, Reason  # noqa: E402

BAD = "<script>alert(1)</script>"


def test_talk_shows_who_spoke_and_the_cards():
    card = Card(product_id="F-001", name="가상 MMF", grade="위험 6등급", reasons=[
        Reason(text="이자를 노려요.", quote="이자 수익을 추구한다"), Reason(text="손실이 날 수 있다.", quote="손실이 날 수 있다.")],
        needs=[NeedCheck(product_id="F-001", need="원금 보장", answer="안 맞음")])
    html = ui.talk_html([Message(role="AI", text="안녕하세요"), Message(role="고객", text="추천해 주세요"),
                         Message(role="AI", text="권해 드려요.", cards=[card])])
    for part in ("안녕하세요", "추천해 주세요", "가상 MMF", "위험 6등급", "이자를 노려요.", "이자 수익을 추구한다", "원금 보장", "안 맞음"):
        assert part in html
    assert html.count("손실이 날 수 있다.") == 1   # 원문을 그대로 보여 준 이유는 근거를 되풀이하지 않는다


def test_everything_from_outside_is_escaped():
    card = Card(product_id="1", name=BAD, grade=BAD, reasons=[Reason(text=BAD, quote=BAD)])
    entry = LogEntry(step="스스로 검사", result="", detail={"product_id": "1", "checks": [
        {"before": BAD, "after": BAD + "2", "why": BAD, "shown": "원문"}]})
    html = ui.talk_html([Message(role="고객", text=BAD), Message(role="AI", text=BAD, quote=BAD, cards=[card])])
    assert "<script" not in html and "<script" not in ui.steps_html([BAD, entry], {"1": BAD})


def test_replaced_sentence_is_struck_out_with_the_original_and_the_reason():
    checks = [{"before": "원금 걱정 없어요", "after": "손실이 날 수 있다.", "why": "손실이 날 수 있음", "shown": "원문"},
              {"before": "이자를 노려요", "after": "이자를 노려요", "why": None, "shown": "그대로"},
              {"before": "두 배로 드려요", "after": None, "why": "인용이 상품 정보에 없음", "shown": "지움"}]
    html = ui.steps_html([LogEntry(step="스스로 검사", result="", detail={"product_id": "F-001", "checks": checks})], {"F-001": "가상 MMF"})
    assert "<del>원금 걱정 없어요</del>" in html and "손실이 날 수 있다." in html and "손실이 날 수 있음" in html
    assert "<del>두 배로 드려요</del>" in html and "<del>이자를 노려요</del>" not in html and "가상 MMF" in html


@pytest.mark.parametrize("entry, words", [
    (LogEntry(step="위험 성향 확인", result="안정형"), ["투자성향", "안정형"]),
    (LogEntry(step="위험 성향 확인", result="진단 없음"), ["진단 없음"]),
    (LogEntry(step="조건 추출", result="조건 2개", detail={"conditions": {
        "purpose": None, "period_months": 36, "amount_won": 30000000, "product_type": "채권형", "risk_preference": None}}),
     ["3년", "3,000만 원", "채권형"]),
    (LogEntry(step="조건 추출", result="조건 0개", detail={"conditions": {"purpose": None}}), ["읽은 조건 없음"]),
    (LogEntry(step="적합성 검사", result="허용 3건, 제외 9건", basis="금융소비자보호법 제17조 제3항"), ["3건", "9건", "제17조"]),
    (LogEntry(step="꼭 원하는 것", result="원금 보장"), ["원금 보장"]),
    (LogEntry(step="직원 확인", result="확인"), ["stamp", "확인"]),
    (LogEntry(step="직원 확인", result="돌려보냄", detail={"reason": "비상금"}), ["돌려보냄", "비상금"]),
])
def test_each_step_is_told_in_plain_words(entry, words):
    html = ui.steps_html([entry], {})
    assert all(word in html for word in words)


def test_customer_words_head_each_round_of_checks():
    html = ui.steps_html(["3년이요", LogEntry(step="위험 성향 확인", result="안정형")], {})
    assert html.index("3년이요") < html.index("안정형")


def test_empty_panel_says_what_will_appear():
    assert ui.EMPTY_STEPS in ui.steps_html([], {})


@pytest.mark.parametrize("months, text", [(36, "3년"), (6, "6개월"), (18, "1년 6개월")])
def test_period(months, text):
    assert ui.period(months) == text


@pytest.mark.parametrize("won, text", [(30000000, "3,000만 원"), (150000000, "1억 5,000만 원"), (100000000, "1억 원"), (5500, "5,500원")])
def test_money(won, text):
    assert ui.money(won) == text


def test_new_product_form_makes_a_product():
    made = ui.make_product(1, "가상 예금", "예금", "정기예금", "없음", True, "만기까지 연 3% 이자를 준다.")
    assert (made.product_id, made.category, made.risk_grade, made.principal_protected) == ("NEW-1", "예금", None, True)
    assert ui.make_product(2, "가상 펀드", "증권", "채권형", "5등급", False, "채권에 투자한다.").risk_grade == 5
    with pytest.raises(ValueError):
        ui.make_product(3, " ", "예금", "정기예금", "없음", True, "설명")


@pytest.mark.filterwarnings("ignore::ResourceWarning", "ignore::pytest.PytestUnraisableExceptionWarning")
def test_page_can_be_built():
    """Gradio가 안에서 연 소켓과 이벤트 루프를 닫지 않아 나는 경고만 넘긴다."""
    assert ui.build_page(lambda: None) is not None
    gc.collect()
