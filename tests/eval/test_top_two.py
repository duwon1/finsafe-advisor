import pytest

from core.models import Product
from eval.exam import ExamItem
from eval.score import ScoreError
from eval.top_two import choose, compare, summarize
from search.embedder import FakeEmbedder
from search.index import Retriever, build_index

SECRET_Q = "비밀질문토큰"
RISK = "위험중립형"


def _product(pid, grade, text):
    return Product(product_id=pid, category="증권", product_type="주식형", product_name=f"비밀상품{pid}", company="",
                   risk_grade=grade, description=text)


PRODUCTS = [_product("S-1", 4, "채권 채권"), _product("S-2", 4, "주식 주식 주식"), _product("S-3", 4, "주식 채권"),
            _product("X-1", 1, "주식 주식 주식 주식")]
BY_ID = {p.product_id: p for p in PRODUCTS}


def make_item(name="i1", gold=("S-2",)):
    return ExamItem(item_id=name, question=f"{SECRET_Q} 주식", risk_type=RISK, gold_ids=list(gold),
                    candidate_ids=["S-1", "X-1", "S-2", "S-3"], unsuitable_ids=["X-1"])


def chosen(item):
    embedder = FakeEmbedder(["주식", "채권"])
    return choose(item, BY_ID, Retriever(build_index(PRODUCTS, embedder), embedder), "r")


def test_takes_the_two_most_similar_of_the_suitable_ones():
    row = chosen(make_item())
    assert row.picks == [2, 3]   # 권할 수 있는 S-1, S-2, S-3 가운데 S-2, S-3. X-1은 더 비슷해도 보기에 없다
    assert row.f1 == pytest.approx(2 / 3)
    assert row.f1_random == pytest.approx(2 * 2 * 1 / (3 * 3))


def test_row_holds_no_text_from_the_exam():
    text = chosen(make_item()).model_dump_json()
    assert SECRET_Q not in text and "비밀상품" not in text and "S-2" not in text


def test_summary_and_paired_difference():
    items = [make_item("i0"), make_item("i1", gold=("S-1",))]
    rows = [chosen(item) for item in items]
    result = summarize(rows, items)
    assert (result["n"], result["f1"]) == (2, round(1 / 3, 4))
    assert result["by_risk_type"][RISK]["n"] == 2
    assert compare(rows, {"i0": 1.0, "i1": 0.5}) == {"f1": 0.75, "difference": round(0.75 - 1 / 3, 4), "ci": [round(1 / 3, 4), 0.5]}


def test_scores_of_other_questions_are_refused():
    with pytest.raises(ScoreError):
        compare([chosen(make_item())], {"i9": 1.0})
