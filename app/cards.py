"""고객에게 보여 주는 상품 카드와 상담 요약, 그리고 거기에 적는 말 가운데 값이 정해져 있어 코드가 쓰는 것."""
from typing import Literal

from pydantic import BaseModel

from agents.explain import Line, Source
from core.models import Conditions, NeedCheck, Product, RiskType
from rules.suitability import is_suitable


class Card(BaseModel):
    """추천한 상품 하나."""
    product_id: str
    name: str
    grade: str
    lines: list[Line] = []        # 무엇에 투자하고 언제 손해를 볼 수 있는지. AI가 쓴 말과 그 근거
    fits: list[str] = []          # 고객이 말한 것에 맞는 점. 코드가 적는다
    needs: list[NeedCheck] = []
    cautions: list[str] = []      # 꼭 알아야 할 점. 원금이 보장되지 않는다는 말은 AI와 상관없이 늘 맨 앞에 있다


SAFER, RISKIER = range(5, 7), range(1, 4)   # 공식 이름이 "낮은 위험"부터인 등급과 "다소 높은 위험"부터인 등급


class Summary(BaseModel):
    """상담 요약. 대화에서 이미 나온 것을 모으기만 하고, AI가 새로 쓰지 않는다."""
    product_id: str
    name: str
    grade: str
    cautions: list[str]
    understood: Literal["확인함", "확인 못 함"] | None   # 이해 확인 결과. 원금이 보장되는 상품은 묻지 않는다
    note: str | None                                     # 그 결과를 고객에게 하는 말. 물은 것만 적는다
    to_ask: list[str]                                    # 판매사에 물어볼 것. 고객이 한 말 그대로


def grade_words(product: Product) -> str:
    return "위험등급 없음" if product.risk_grade is None else f"위험 {product.risk_grade}등급"


def kind_line(product: Product) -> Line:
    return Line(text=f"{product.product_type} 상품이에요.", source=Source(label="상품 정보", text=f"종류: {product.product_type}"))


def risk_order(products: list[Product]) -> str:
    """어느 상품이 더 위험한지. 1등급이 가장 위험하다. 등급이 없는 상품은 견주지 않는다."""
    graded = {n: p.risk_grade for n, p in enumerate(products, 1) if p.risk_grade is not None}
    if len(graded) < 2:
        return ""
    top = [n for n, grade in graded.items() if grade == min(graded.values())]
    names = "과 ".join(f"{n}번" for n in top)
    if len(top) == len(graded):
        return "위험등급은 같아요." if len(graded) == len(products) else f"{names}은 위험등급이 같아요."
    if len(graded) == 2:
        return f"{names}이 {next(n for n in graded if n not in top)}번보다 더 위험해요."
    return f"{names}이 가장 위험해요."


def fit_points(product: Product, conditions: Conditions, risk_type: RiskType) -> list[str]:
    points = []
    if product.risk_grade is not None and is_suitable(risk_type, product):
        points.append(f"투자성향({risk_type})에 맞는 위험등급이에요")
    if product.principal_protected:
        points.append("원금이 보장되는 상품이에요")
    if conditions.product_type is not None and conditions.product_type == product.product_type:
        points.append(f"말씀하신 {product.product_type} 상품이에요")
    if conditions.risk_preference == "낮게" and (product.principal_protected or product.risk_grade in SAFER):
        points.append("위험이 낮은 상품을 바라신 말씀에 맞아요")
    if conditions.risk_preference == "높게" and product.risk_grade in RISKIER:
        points.append("위험을 더 감수하겠다는 말씀에 맞아요")
    return points
