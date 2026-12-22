import pytest

from agents.flow import SEARCH_ERROR_MESSAGE, consult
from agents.llm import FakeLLM
from search.embedder import FakeEmbedder, SearchError
from search.index import Retriever, build_index

CONDITIONS = {"purpose": "장기 투자", "period_months": 120, "amount_won": 10000000}
QUESTION = "주식 주식 펀드로 10년 묻어 두려고 합니다."


@pytest.fixture
def retriever(products):
    e = FakeEmbedder(["주식", "채권"])
    return Retriever(build_index(products, e), e)


def steps(result):
    return [e["step"] for e in result.log["entries"]]


def entry(result, step):
    return next(e for e in result.log["entries"] if e["step"] == step)


def test_llm_sees_only_the_shortlist(customer_by_id, products, retriever):
    llm = FakeLLM([CONDITIONS, {"recommendations": []}])
    result = consult(customer_by_id["C-C"], QUESTION, products, llm, retriever=retriever, top_k=3)
    shortlist = entry(result, "후보 검색")["detail"]["shortlist"]
    assert len(shortlist) == 3
    prompt = llm.calls[1]["user"]
    assert all(f"상품 ID: {pid}" in prompt for pid in shortlist)
    assert sum(f"상품 ID: {p.product_id}" in prompt for p in products) == 3
    assert steps(result) == ["위험 성향 확인", "조건 추출", "적합성 검사", "후보 검색", "추천 선택", "사실 검증"]
    assert entry(result, "후보 검색")["detail"]["searched"] == 12


def test_exclusions_are_bounded_and_log_has_counts(customer_by_id, products, retriever):
    llm = FakeLLM([CONDITIONS, {"recommendations": []}])
    result = consult(customer_by_id["C-A"], QUESTION, products, llm, retriever=retriever)
    assert len(result.exclusions) == 5
    detail = entry(result, "적합성 검사")["detail"]
    assert (detail["allowed_count"], detail["excluded_count"]) == (3, 9)
    assert sum(detail["excluded_by_grade"].values()) == 9
    assert "exclusions" not in detail
    assert entry(result, "후보 검색")["detail"]["shown_exclusions"] == [e.product_id for e in result.exclusions]
    assert len(entry(result, "후보 검색")["detail"]["shortlist"]) == 3


def test_pick_outside_shortlist_is_dropped(customer_by_id, products, retriever):
    llm = FakeLLM([CONDITIONS, {"recommendations": [
        {"product_id": "F-001", "reasons": [{"text": "안정적입니다.", "quote": "언제든 환매할 수 있다"}]}]}])
    result = consult(customer_by_id["C-C"], QUESTION, products, llm, retriever=retriever, top_k=2)
    assert "F-001" not in entry(result, "후보 검색")["detail"]["shortlist"]
    assert result.status == "추천 없음"
    assert result.dropped[0].reason == "후보에 없는 상품"


def test_search_failure_ends_with_error_status(customer_by_id, products):
    class Broken:
        def top_k(self, query, products, k):
            raise SearchError("down")

    llm = FakeLLM([CONDITIONS])
    result = consult(customer_by_id["C-C"], QUESTION, products, llm, retriever=Broken())
    assert (result.status, result.message, result.exclusions) == ("오류", SEARCH_ERROR_MESSAGE, [])
    assert entry(result, "후보 검색")["result"] == "오류"
    assert entry(result, "후보 검색")["detail"]["reason"] == "down"
    assert len(llm.calls) == 1


def test_nothing_allowed_ends_without_calling_recommender(customer_by_id, products, retriever):
    risky = [p for p in products if p.risk_grade is not None and p.risk_grade <= 3]
    llm = FakeLLM([CONDITIONS])
    result = consult(customer_by_id["C-A"], QUESTION, risky, llm, retriever=retriever)
    assert result.status == "추천 없음"
    assert 0 < len(result.exclusions) <= 5
    assert len(llm.calls) == 1
    search = entry(result, "후보 검색")
    assert search["result"] == "후보 0건"
    assert search["detail"]["shortlist"] == []
    assert search["detail"]["shown_exclusions"] == [e.product_id for e in result.exclusions]


def test_stated_product_type_comes_first_and_is_logged(customer_by_id, products, retriever):
    conditions = {**CONDITIONS, "product_type": "채권형"}
    llm = FakeLLM([conditions, {"recommendations": []}])
    result = consult(customer_by_id["C-C"], QUESTION, products, llm, retriever=retriever, top_k=5)
    detail = entry(result, "후보 검색")["detail"]
    bonds = {p.product_id for p in products if p.product_type == "채권형"}
    assert bonds
    shortlist = detail["shortlist"]
    assert set(shortlist[:len(bonds)]) == bonds
    assert (detail["product_type"], detail["risk_preference"]) == ("채권형", None)
    assert detail["matched"] == [int(pid in bonds) for pid in shortlist]
    prompt = llm.calls[1]["user"]
    assert "product_type" not in prompt and "risk_preference" not in prompt
    assert not any(line.startswith(("원하는 상품", "위험 선호")) for line in prompt.splitlines())


def test_stable_customer_never_gets_riskier_candidates(customer_by_id, products, retriever, product_by_id):
    conditions = {**CONDITIONS, "risk_preference": "높게"}
    llm = FakeLLM([conditions, {"recommendations": []}])
    result = consult(customer_by_id["C-A"], QUESTION, products, llm, retriever=retriever)
    shortlist = entry(result, "후보 검색")["detail"]["shortlist"]
    assert shortlist
    assert all(product_by_id[pid].risk_grade in (6, None) for pid in shortlist)
