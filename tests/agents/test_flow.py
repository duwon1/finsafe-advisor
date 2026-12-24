from agents.extractor import FOLLOW_UP_MESSAGE
from agents.flow import (
    DIAGNOSIS_MESSAGE,
    ERROR_MESSAGE,
    NO_GROUNDED_MESSAGE,
    NO_SUITABLE_MESSAGE,
    consult,
)
from agents.llm import FakeLLM

A_QUESTION = "퇴직금 중 3천만 원을 3년 정도 안전하게 굴리고 싶어요."
A_CONDITIONS = {"purpose": "노후 자금 운용", "period_months": 36, "amount_won": 30000000}
GOOD = {"text": "총보수가 연 0.15%로 낮고 3년 동안 운용하기 좋습니다.", "quote": "총보수는 연 0.15%이며 환매수수료는 없다"}
WRONG_NUMBER = {"text": "총보수가 연 0.9%입니다.", "quote": "언제든 환매할 수 있다"}
F002 = {"text": "만기가 짧은 국채에 투자합니다.", "quote": "잔존 만기 1년 이내의 국채와 통안채에 투자한다"}


def test_normal_recommendation_for_stable_customer(customer_by_id, products):
    llm = FakeLLM([A_CONDITIONS, {"recommendations": [
        {"product_id": "F-001", "reasons": [GOOD, WRONG_NUMBER]},
        {"product_id": "F-002", "reasons": [F002]}]}])
    result = consult(customer_by_id["C-A"], A_QUESTION, products, llm)
    assert result.status == "추천"
    assert [r.product_id for r in result.recommendations] == ["F-001", "F-002"]
    assert len(result.recommendations[0].reasons) == 1
    assert result.removed_sentences[0].reason == "숫자가 상품 정보와 다름: 0.9"
    assert len(result.exclusions) == 9
    assert "F-008" not in llm.calls[1]["user"]
    assert [e["step"] for e in result.log["entries"]] == [
        "위험 성향 확인", "조건 추출", "적합성 검사", "추천 선택", "사실 검증"]
    assert result.log["approval"] == "대기"
    suitability_entry = result.log["entries"][2]
    assert suitability_entry["basis"] == "금융소비자보호법 제17조 제3항"
    assert len(suitability_entry["detail"]["exclusions"]) == 9
    assert result.log["entries"][4]["detail"]["removed_sentences"][0]["text"] == "총보수가 연 0.9%입니다."


def test_missing_risk_type_asks_for_diagnosis(customer_by_id, products):
    llm = FakeLLM([])
    result = consult(customer_by_id["C-D"], "매달 30만 원씩 넣을 상품?", products, llm)
    assert (result.status, result.message) == ("진단 요청", DIAGNOSIS_MESSAGE)
    assert llm.calls == []


def test_no_conditions_asks_follow_up(customer_by_id, products):
    llm = FakeLLM([{}])
    result = consult(customer_by_id["C-C"], "괜찮은 펀드 하나 추천해 주세요.", products, llm)
    assert (result.status, result.message) == ("추가 질문", FOLLOW_UP_MESSAGE)
    assert len(llm.calls) == 1


def test_all_candidates_unsuitable_skips_recommender(customer_by_id, product_by_id):
    llm = FakeLLM([A_CONDITIONS])
    result = consult(customer_by_id["C-A"], A_QUESTION, [product_by_id["F-008"], product_by_id["F-010"]], llm)
    assert (result.status, result.message) == ("추천 없음", NO_SUITABLE_MESSAGE)
    assert len(llm.calls) == 1


def test_invented_or_excluded_products_never_reach_the_customer(customer_by_id, products):
    # F-999는 지어낸 상품, F-008은 적합성 검사에서 빠진 상품이다
    llm = FakeLLM([A_CONDITIONS, {"recommendations": [
        {"product_id": "F-999", "reasons": [GOOD]}, {"product_id": "F-008", "reasons": [GOOD]}]}])
    result = consult(customer_by_id["C-A"], A_QUESTION, products, llm)
    assert (result.status, result.message) == ("추천 없음", NO_GROUNDED_MESSAGE)
    assert result.recommendations == []
    assert [(d.product_id, d.reason) for d in result.dropped] == [
        ("F-999", "후보에 없는 상품"), ("F-008", "후보에 없는 상품")]


def test_unreadable_llm_output_ends_with_error(customer_by_id, products):
    result = consult(customer_by_id["C-A"], A_QUESTION, products, FakeLLM(["not json"]))
    assert (result.status, result.message) == ("오류", ERROR_MESSAGE)


def test_customer_age_in_reason_is_not_a_wrong_number(customer_by_id, products):
    # 「60대」는 흐름이 추천 프롬프트에 넣은 고객 나이다. F-001 설명에는 60이 없다.
    age = {"text": "60대 고객님께 맞습니다.", "quote": "총보수는 연 0.15%이며 환매수수료는 없다"}
    llm = FakeLLM([A_CONDITIONS, {"recommendations": [{"product_id": "F-001", "reasons": [age]}]}])
    result = consult(customer_by_id["C-A"], A_QUESTION, products, llm)
    assert result.status == "추천"
    assert result.removed_sentences == []
    assert [r.text for r in result.recommendations[0].reasons] == ["60대 고객님께 맞습니다."]


def test_unreadable_recommender_output_ends_with_error(customer_by_id, products):
    result = consult(customer_by_id["C-A"], A_QUESTION, products, FakeLLM([A_CONDITIONS, "not json"]))
    assert (result.status, result.message) == ("오류", ERROR_MESSAGE)
    last = result.log["entries"][-1]
    assert (last["step"], last["result"]) == ("추천 선택", "오류")
    assert result.log["approval"] is None


def test_conditions_and_recommendation_can_use_different_models(customer_by_id, products):
    """파인튜닝한 모델은 상품은 잘 고르지만 조건 읽기는 조금 나빠졌다. 그래서 일을 나눈다."""
    reader, chooser = FakeLLM([A_CONDITIONS]), FakeLLM([{"recommendations": [{"product_id": "F-001", "reasons": [
        {"text": "여유 자금을 잠시 두기에 알맞습니다.", "quote": "총보수는 연 0.15%이며"}]}]}])
    reader.model, chooser.model = "base", "tuned"
    result = consult(customer_by_id["C-A"], A_QUESTION, products, reader, recommend_llm=chooser)
    assert result.status == "추천" and len(reader.calls) == len(chooser.calls) == 1
    used = [step["detail"]["model"] for step in result.log["entries"] if "model" in step["detail"]]
    assert used == ["base", "tuned"]


def test_one_model_does_both_when_no_other_is_given(customer_by_id, products):
    llm = FakeLLM([A_CONDITIONS, {"recommendations": []}])
    consult(customer_by_id["C-A"], A_QUESTION, products, llm)
    assert len(llm.calls) == 2
