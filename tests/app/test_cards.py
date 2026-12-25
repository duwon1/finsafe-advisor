"""코드가 만드는 말(app/cards.py): 어느 상품이 더 위험한지, 고객의 말에 어디가 맞는지."""
import pytest

from app.cards import fit_points, risk_order
from core.models import Conditions, Product


def make(grade, kind="채권형", protected=False):
    return Product(product_id=f"P{grade}{kind}", category="증권" if grade else "예금", product_type=kind, product_name="상품", company="",
                   risk_grade=grade, principal_protected=protected, description="d")


@pytest.mark.parametrize("grades, words", [
    ([5], ""),
    ([2, 5], "1번이 2번보다 더 위험해요."),
    ([5, 2], "2번이 1번보다 더 위험해요."),
    ([5, 5], "위험등급은 같아요."),
    ([5, 5, 5], "위험등급은 같아요."),
    ([2, 5, 6], "1번이 가장 위험해요."),
    ([2, 2, 5], "1번과 2번이 가장 위험해요."),
    ([5, None], ""),               # 등급이 없는 상품은 견주지 않는다
    ([2, 5, None], "1번이 2번보다 더 위험해요."),
    ([5, 5, None], "1번과 2번은 위험등급이 같아요."),
])
def test_which_is_riskier_comes_from_the_grades(grades, words):
    assert risk_order([make(g) for g in grades]) == words


def test_fit_points_come_from_what_the_customer_said():
    said = Conditions(product_type="채권형", risk_preference="낮게")
    assert fit_points(make(6), said, "안정추구형") == ["투자성향(안정추구형)에 맞는 위험등급이에요", "말씀하신 채권형 상품이에요", "위험이 낮은 상품을 바라신 말씀에 맞아요"]
    assert fit_points(make(5), Conditions(), "안정추구형") == ["투자성향(안정추구형)에 맞는 위험등급이에요"]
    assert fit_points(make(3, "주식형"), Conditions(risk_preference="높게"), "공격투자형")[-1] == "위험을 더 감수하겠다는 말씀에 맞아요"


@pytest.mark.parametrize("grade, preference, risk_type", [(6, "높게", "안정형"), (5, "높게", "안정추구형"), (4, "낮게", "공격투자형"), (4, "높게", "위험중립형")])
def test_a_grade_is_never_called_what_it_is_not(grade, preference, risk_type):
    """검토에서 찾음: 6등급(매우 낮은 위험) 카드에 "위험을 더 감수하겠다는 말씀에 맞아요"라고 적었다."""
    assert fit_points(make(grade), Conditions(risk_preference=preference), risk_type) == [f"투자성향({risk_type})에 맞는 위험등급이에요"]


def test_a_deposit_has_no_grade_to_fit():
    assert fit_points(make(None, "정기예금", protected=True), Conditions(risk_preference="낮게"), "안정형") == ["원금이 보장되는 상품이에요", "위험이 낮은 상품을 바라신 말씀에 맞아요"]
