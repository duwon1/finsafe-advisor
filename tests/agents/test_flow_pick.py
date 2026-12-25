"""이유를 쓰지 않고 번호로만 고르는 흐름(consult의 pick_only)."""
from agents.flow import ERROR_MESSAGE, NO_PICK_MESSAGE, consult
from agents.llm import FakeLLM

QUESTION = "퇴직금 중 3천만 원을 3년 정도 안전하게 굴리고 싶어요."
CONDITIONS = {"purpose": "퇴직금 운용", "period_months": 36, "amount_won": 30000000}
LOSS = "투자원금의 손실이 발생할 수 있다"


def run(customer, products, pick, judge):
    seen, llm, picker, judge = [], FakeLLM([CONDITIONS]), FakeLLM([pick]), FakeLLM(judge)
    picker.model = "picker"
    result = consult(customer, QUESTION, products, llm, recommend_llm=picker, judge_llm=judge, pick_only=True, on_step=lambda e: seen.append(e.step))
    return result, seen, picker, judge


def test_picked_products_come_back_without_reasons(customer_by_id, products):
    result, seen, picker, judge = run(customer_by_id["C-A"], products, {"picks": [2, 1]}, [{"needs": []}])
    assert (result.status, result.picked, result.recommendations) == ("추천", ["F-002", "F-001"], [])
    assert seen == ["위험 성향 확인", "조건 추출", "적합성 검사", "추천 선택", "꼭 원하는 것"] and result.log["approval"] == "대기"
    assert result.log["entries"][3]["detail"] == {"recommended": ["F-002", "F-001"], "model": "picker"}
    assert len(judge.calls) == 1   # 꼭 원하는 것이 없으면 상품마다 묻지 않는다


def test_only_suitable_products_are_offered_to_the_picker(customer_by_id, products):
    _, _, picker, _ = run(customer_by_id["C-A"], products, {"picks": [1]}, [{"needs": []}])
    assert "한빛 개인 MMF" in picker.calls[0]["user"] and "코리아성장" not in picker.calls[0]["user"]   # 안정형에게 2등급은 보이지도 않는다


def test_each_picked_product_is_checked_against_what_the_customer_must_have(customer_by_id, products):
    answers = [{"needs": ["원금 보장"]}, {"needs": [{"quote": LOSS, "answer": "안 맞음"}]}, {"needs": [{"quote": "지어낸 구절이라 없다", "answer": "맞음"}]}]
    result, *_ = run(customer_by_id["C-A"], products, {"picks": [1, 2]}, answers)
    assert result.needs == ["원금 보장"]
    assert [(n.product_id, n.answer) for n in result.need_checks] == [("F-001", "안 맞음"), ("F-002", "정보에 없음")]   # 근거 없는 "맞음"은 믿지 않는다


def test_nothing_picked_is_no_recommendation(customer_by_id, products):
    result, seen, *_ = run(customer_by_id["C-A"], products, {"picks": []}, [])
    assert (result.status, result.message, seen[-1]) == ("추천 없음", NO_PICK_MESSAGE, "추천 선택")


def test_an_answer_that_cannot_be_read_is_an_error(customer_by_id, products):
    result, *_ = run(customer_by_id["C-A"], products, {"picks": [99]}, [])
    assert (result.status, result.message) == ("오류", ERROR_MESSAGE)
