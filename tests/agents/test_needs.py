from agents.llm import FakeLLM
from agents.needs import MAX_NEEDS, NEEDS_SYSTEM_PROMPT, check_needs, extract_needs, missing_needs, wants_insurance
from core.models import ConsultResult, NeedCheck, Product, Reason, Recommendation


def test_needs_are_trimmed_and_limited():
    llm = FakeLLM([{"needs": [" 원금 보장 ", "", "원금 보장", "중간에 빼기", "수수료 없음", "하나 더"]}])
    assert extract_needs("원금 보장되는 걸로요", llm) == ["원금 보장", "중간에 빼기", "수수료 없음"]
    assert MAX_NEEDS == 3 and "원금 보장되는 걸로요" in llm.calls[0]["user"]


def test_a_deposit_is_a_need_because_the_kinds_have_no_such_name():
    """조건 읽기가 아는 종류 여섯 가지에 예금이 없어서, 예금을 달라는 말이 사라지고 말없이 펀드를 권했다."""
    from agents.extractor import EXTRACT_SYSTEM_PROMPT
    assert "예금" not in EXTRACT_SYSTEM_PROMPT and "예금이나 적금을 들고 싶다고 했으면" in NEEDS_SYSTEM_PROMPT


def test_unreadable_answer_means_no_needs():
    assert extract_needs("추천해 주세요", FakeLLM(["not json"])) == []


def result(*answers):
    return ConsultResult(
        status="추천", customer_id="C", question="q", needs=["원금 보장", "중간에 빼기"],
        recommendations=[Recommendation(product_id=pid, reasons=[Reason(text="t", quote="q")]) for pid in ("P1", "P2")],
        need_checks=[NeedCheck(product_id=pid, need=need, answer=answer) for pid, need, answer in answers])


def test_need_is_missing_when_no_recommended_product_meets_it():
    got = result(("P1", "원금 보장", "안 맞음"), ("P2", "원금 보장", "정보에 없음"), ("P2", "중간에 빼기", "맞음"))
    assert missing_needs(got) == ["원금 보장"]


def test_dropped_products_do_not_meet_a_need():
    """추천에서 빠진 상품이 맞아도 고객은 고를 수 없다."""
    assert missing_needs(result(("P9", "원금 보장", "맞음"), ("P1", "중간에 빼기", "맞음"))) == ["원금 보장"]


def test_whether_the_customer_wants_insurance_is_read_by_the_model():
    """"보험"이라는 글자를 찾지 않는다. "예금보험이 되나요"는 보험을 찾는 말이 아니다."""
    assert wants_insurance("병원비가 걱정돼요", FakeLLM([{"wants_insurance": True}]))
    assert not wants_insurance("예금보험이 되는 예금이요", FakeLLM([{"wants_insurance": False}]))
    assert not wants_insurance("음", FakeLLM(["not json"]))


FUND = Product(product_id="N-1", category="증권", product_type="채권형", product_name="펀드", company="", risk_grade=5,
               description="국채에 투자한다. 언제든 환매할 수 있다. 투자원금의 손실이 발생할 수 있다.")


def test_needs_are_checked_with_the_product_information_only():
    llm = FakeLLM([{"needs": [{"quote": "언제든 환매할 수 있다", "answer": "맞음"}, {"quote": "원금 보장 여부: 보장 아님", "answer": "안 맞음"}]}])
    got = check_needs(FUND, ["중간에 빼기", "원금 보장"], llm)
    assert [(n.need, n.answer, n.quote) for n in got] == [("중간에 빼기", "맞음", "언제든 환매할 수 있다."), ("원금 보장", "안 맞음", "원금 보장 여부: 보장 아님")]
    assert FUND.description in llm.calls[0]["user"] and "고객이 한 말" not in llm.calls[0]["user"]


def test_needs_that_could_not_be_checked_are_not_called_met():
    assert [n.answer for n in check_needs(FUND, ["중간에 빼기"], FakeLLM(["not json"]))] == ["정보에 없음"]


def test_a_need_met_by_a_picked_product_is_not_missing():
    checks = [NeedCheck(product_id="P1", need="원금 보장", answer="맞음"), NeedCheck(product_id="P9", need="중간에 빼기", answer="맞음")]
    got = ConsultResult(status="추천", customer_id="C", question="q", needs=["원금 보장", "중간에 빼기"], picked=["P1"], need_checks=checks)
    assert missing_needs(got) == ["중간에 빼기"]


def test_the_other_fields_can_meet_a_need(products):
    product = products[0].model_copy(update={"details": {"중도해지": "중도해지 가능"}})
    llm = FakeLLM([{"needs": [{"quote": "중도해지: 중도해지 가능", "answer": "맞음"}]}])
    [check] = check_needs(product, ["중간에 뺄 수 있는 것"], llm)
    assert (check.answer, check.quote) == ("맞음", "중도해지: 중도해지 가능")
