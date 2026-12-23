import pytest

from core.models import Conditions, Product
from search.shortlist import build_shortlist, match_count, preferred_grades


@pytest.mark.parametrize("risk_type, high, low", [
    ("공격투자형", {1, 2, 3}, {4, 5, 6}),
    ("적극투자형", {2, 3}, {5, 6}),
    ("위험중립형", {4}, {6}),
    ("안정추구형", {5}, {6}),
    ("안정형", {6}, {6}),
])
def test_preferred_grades(risk_type, high, low):
    assert preferred_grades(risk_type, "높게") == high
    assert preferred_grades(risk_type, "낮게") == low


def p(pid, ptype, grade, name=None):
    return Product(product_id=pid, category="증권", product_type=ptype,
                   product_name=name or f"가짜 펀드 {pid}", company="", risk_grade=grade, description="설명")


RANKED = [p("1", "채권형", 5), p("2", "주식형", 5), p("3", "채권형", 2), p("4", "주식형", 2), p("5", "주식형", 3)]


def ids(products):
    return [x.product_id for x in products]


def test_more_matches_first_then_similarity_order():
    both = Conditions(product_type="주식형", risk_preference="높게")
    assert ids(build_shortlist(RANKED, both, "적극투자형", 5)) == ["4", "5", "2", "3", "1"]


def test_no_conditions_keeps_similarity_order():
    assert ids(build_shortlist(RANKED, Conditions(), "적극투자형", 3)) == ["1", "2", "3"]


def test_fills_with_the_rest_when_matches_run_out():
    c = Conditions(product_type="파생형")
    assert ids(build_shortlist(RANKED, c, "적극투자형", 3)) == ["1", "2", "3"]


def test_one_share_class_per_fund():
    ranked = [p("1", "주식형", 2, "가짜 성장(주식)A"), p("2", "주식형", 2, "가짜 성장(주식)C-e"),
              p("3", "주식형", 2, "가짜 배당(주식)A")]
    assert ids(build_shortlist(ranked, Conditions(), "적극투자형", 3)) == ["1", "3"]


def test_product_without_grade_never_matches_risk_preference():
    ranked = [p("1", "주식형", None), p("2", "주식형", 2)]
    c = Conditions(risk_preference="높게")
    assert ids(build_shortlist(ranked, c, "공격투자형", 2)) == ["2", "1"]


def test_protected_product_without_a_grade_counts_as_safe():
    """예금에는 위험등급이 없다. "안전하게"라고 했을 때 펀드에 밀려 후보에서 빠지면 안 된다."""
    deposit = p("D", "정기예금", None).model_copy(update={"category": "예금", "principal_protected": True})
    funds = [p(f"F{n}", "채권형", 6) for n in range(12)]
    assert ids(build_shortlist([deposit, *funds], Conditions(risk_preference="낮게"), "안정형", 10))[0] == "D"
    assert match_count(deposit, Conditions(risk_preference="높게"), "안정형") == 0

