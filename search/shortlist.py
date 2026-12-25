"""유사도 순위를 고객이 말한 조건에 맞는 상품이 앞에 오도록 다시 세운다. 적합성 검사가 끝난 상품만 받는다."""
from core.catalog import fund_family
from core.models import Conditions, Product, RiskPreference, RiskType
from rules.suitability import LOWEST_RISK_GRADE, MIN_ALLOWED_GRADE


def preferred_grades(risk_type: RiskType, preference: RiskPreference) -> set[int]:
    """허용 등급 중 위험한 쪽(높게) 또는 안전한 쪽(낮게) 끝에서 절반(최소 1개)."""
    allowed = list(range(MIN_ALLOWED_GRADE[risk_type], LOWEST_RISK_GRADE + 1))
    n = max(1, len(allowed) // 2)
    return set(allowed[:n] if preference == "높게" else allowed[-n:])


def fits_preference(product: Product, preference: RiskPreference | None, risk_type: RiskType) -> bool:
    """위험등급을 모르는 상품은 위험 선호에 맞지 않는다. 다만 원금이 보장되면 "낮게"에 맞는다."""
    if preference is None:
        return False
    if product.risk_grade is None:
        return preference == "낮게" and product.principal_protected
    return product.risk_grade in preferred_grades(risk_type, preference)


def match_count(product: Product, conditions: Conditions, risk_type: RiskType) -> int:
    """상품이 맞는 조건 수(0~2)."""
    same_kind = conditions.product_type is not None and product.product_type == conditions.product_type
    return same_kind + fits_preference(product, conditions.risk_preference, risk_type)


def build_shortlist(ranked: list[Product], conditions: Conditions, risk_type: RiskType,
                    k: int) -> list[Product]:
    """맞는 조건이 많은 순(같으면 유사도 순서 유지)으로 세우고, 펀드마다 첫 상품만 남겨 k개."""
    ordered = sorted(ranked, key=lambda p: -match_count(p, conditions, risk_type))
    seen: set[str] = set()
    result: list[Product] = []
    for product in ordered:
        family = fund_family(product.product_name)
        if family in seen:
            continue
        seen.add(family)
        result.append(product)
        if len(result) == k:
            break
    return result
