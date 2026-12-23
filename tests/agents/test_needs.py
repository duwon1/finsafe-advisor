from agents.llm import FakeLLM
from agents.needs import MAX_NEEDS, extract_needs, missing_needs
from core.models import ConsultResult, NeedCheck, Reason, Recommendation


def test_needs_are_trimmed_and_limited():
    llm = FakeLLM([{"needs": [" 원금 보장 ", "", "원금 보장", "중간에 빼기", "수수료 없음", "하나 더"]}])
    assert extract_needs("원금 보장되는 걸로요", llm) == ["원금 보장", "중간에 빼기", "수수료 없음"]
    assert MAX_NEEDS == 3 and "원금 보장되는 걸로요" in llm.calls[0]["user"]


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
