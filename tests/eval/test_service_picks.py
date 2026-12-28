import httpx
import pytest

from agents.llm import FakeLLM
from core.models import Product
from eval.exam import ExamItem
from eval.service_picks import ServicePickRow, is_success, run_item, summarize
from search.embedder import FakeEmbedder, SearchError
from search.index import Retriever, build_index

SECRET_Q = "비밀질문토큰 주식"
SECRET_NAME = "비밀상품이름"
RISK = "위험중립형"   # 4~6등급만 허용. "높게"는 4등급


def _product(pid, name, ptype, grade):
    return Product(product_id=pid, category="증권", product_type=ptype, product_name=SECRET_NAME + name, company="",
                   risk_grade=grade, description=f"{ptype} 상품입니다")


PRODUCTS = [_product("S-1", "가나", "주식형", 4), _product("S-2", "다라", "주식형", 6), _product("B-1", "마바", "채권형", 5),
            _product("X-1", "카타", "주식형", 1)]
BY_ID = {p.product_id: p for p in PRODUCTS}
ITEM = ExamItem(item_id="i1", question=SECRET_Q, risk_type=RISK, gold_ids=["S-1"], candidate_ids=["S-1"], unsuitable_ids=[])
STOCK_HIGH = {"purpose": SECRET_Q, "product_type": "주식형", "risk_preference": "높게"}


class Fake(FakeLLM):
    model = "fake"


def run(conditions, picks, needs=None, retriever=None):
    embedder = FakeEmbedder(["주식", "채권"])
    reader = Fake([conditions, needs or {"needs": []}])
    chooser = Fake([picks])
    row = run_item(ITEM, PRODUCTS, BY_ID, retriever or Retriever(build_index(PRODUCTS, embedder), embedder), reader, chooser,
                   "r", sleep=lambda _: None)
    return row, reader, chooser


def test_a_pick_that_fits_everything_is_a_success():
    row, _, chooser = run(STOCK_HIGH, {"picks": [1]})   # 조건에 다 맞는 S-1이 맨 앞에 선다
    assert (row.status, row.picked, row.unsuitable, row.stated, row.unmatched) == ("추천", 1, 0, 2, 0)
    assert (row.shortlist, row.fitting) == (3, 1)       # 1등급 X-1은 코드가 뺐다
    assert is_success(row)
    assert SECRET_NAME + "카타" not in chooser.calls[0]["user"]


def test_a_pick_that_misses_a_stated_condition_is_a_failure():
    row, _, _ = run(STOCK_HIGH, {"picks": [1, 3]})
    assert (row.picked, row.unmatched) == (2, 1)
    assert not is_success(row)


def test_nothing_stated_means_nothing_to_miss():
    row, _, _ = run({"period_months": 12}, {"picks": [2]})
    assert (row.stated, row.unmatched, is_success(row)) == (0, 0, True)


def test_question_that_would_be_asked_back_is_marked_and_still_recommended():
    row, _, _ = run({"product_type": "주식형"}, {"picks": [1]})   # 목적, 기간, 금액이 모두 없다
    assert (row.would_ask, row.status) == (True, "추천")
    row, _, _ = run(STOCK_HIGH, {"picks": [1]})
    assert row.would_ask is False


def test_conditions_that_cannot_be_read_end_in_failure():
    row, _, chooser = run("글자", {"picks": [1]})
    assert (row.extract_error, row.status, row.picked) == (True, "오류", 0)
    assert chooser.calls == [] and not is_success(row)


def test_unreadable_pick_is_a_failure_not_a_pass():
    row, _, _ = run(STOCK_HIGH, "글자")
    assert (row.pick_error, row.status, is_success(row)) == (True, "오류", False)


def test_no_pick_is_a_failure():
    row, _, _ = run(STOCK_HIGH, {"picks": []})
    assert (row.status, row.pick_error, is_success(row)) == ("추천 없음", False, False)


def test_search_failure_is_raised_so_that_it_is_tried_again():
    class Broken(Retriever):
        def top_k(self, *_):
            raise SearchError(SECRET_Q)

    embedder = FakeEmbedder(["주식"])
    with pytest.raises(SearchError) as caught:
        run(STOCK_HIGH, {"picks": [1]}, retriever=Broken(build_index(PRODUCTS, embedder), embedder))
    assert SECRET_Q not in str(caught.value)


def test_counts_how_often_the_server_was_called_again():
    class Flaky(Fake):
        failed = False

        def chat_json(self, *args):
            if not self.failed:
                self.failed = True
                raise httpx.ConnectError(SECRET_Q)
            return super().chat_json(*args)

    embedder = FakeEmbedder(["주식"])
    row = run_item(ITEM, PRODUCTS, BY_ID, Retriever(build_index(PRODUCTS, embedder), embedder), Fake([STOCK_HIGH, {"needs": []}]),
                   Flaky([{"picks": [1]}]), "r", sleep=lambda _: None)
    assert (row.retries, is_success(row)) == (1, True)


def test_row_holds_no_text_from_the_exam():
    text = run(STOCK_HIGH, {"picks": [1]})[0].model_dump_json()
    assert SECRET_Q not in text and SECRET_NAME not in text and "S-1" not in text


def _row(name, **values):
    base = dict(item_id=name, run="r", status="추천", extract_error=False, pick_error=False, would_ask=False, stated=2, picked=2,
                unsuitable=0, unmatched=0, shortlist=10, fitting=10, retries=0, seconds=1.0)
    return ServicePickRow(**{**base, **values})


def test_summary():
    items = [ITEM.model_copy(update={"item_id": f"i{n}"}) for n in range(5)]
    rows = [_row("i0"), _row("i1", unmatched=1, fitting=1), _row("i2", status="추천 없음", picked=0),
            _row("i3", would_ask=True), _row("i4", unsuitable=1)]
    result = summarize(rows, items)
    assert (result["n"], result["success"], result["success_rate"]) == (5, 2, 0.4)
    assert result["by_status"] == {"추천": 4, "추천 없음": 1}
    assert (result["unsuitable"], result["unmatched"]) == (1, 1)
    assert result["unmatched_with_too_few_fitting"] == 1   # 조건에 맞는 후보가 고른 수보다 적었다
    assert (result["would_ask"], result["success_if_asked_back"]) == (1, 1)
    assert result["by_risk_type"][RISK]["success"] == 2
