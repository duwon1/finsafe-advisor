from pydantic import BaseModel

from core.models import Exclusion, Product, RiskType

# 출처: 신한투자증권 「투자자성향별 적합금융상품 분류표」
# (https://ir.shinhaninvest.com/siw/banking-lending/customer-info/investor_tab2/contents.do, 2026-12-20 확인).
# 금융투자협회 표준투자권유준칙 10-1은 대응표를 회사가 [별표]로 정하게 한다.
# 실제 데이터의 등급 체계를 확인한 뒤 다시 본다 (설계 12장 1·2번).
MIN_ALLOWED_GRADE: dict[RiskType, int] = {
    "공격투자형": 1,
    "적극투자형": 2,
    "위험중립형": 4,
    "안정추구형": 5,
    "안정형": 6,
}

SUITABILITY_BASIS = "금융소비자보호법 제17조 제3항"

LOWEST_RISK_GRADE = 6


class SuitabilityResult(BaseModel):
    allowed: list[Product]
    exclusions: list[Exclusion]


def is_subject(product: Product) -> bool:
    """증권은 항상 적합성 검사 대상, 보험과 예금은 위험등급이 있는 것만 대상 (설계 5장).

    금소법 제17조 제2항 제2호는 투자성 상품과 "운용 실적에 따라 수익률 등의 변동 가능성이 있는 …
    대통령령으로 정하는 예금성 상품"을 든다. 이자가 정해진 보통 예금은 여기에 들지 않는다(2026-12-23 조문 확인).
    """
    return product.category == "증권" or product.risk_grade is not None


def is_suitable(risk_type: RiskType, product: Product) -> bool:
    if not is_subject(product):
        return True
    if product.risk_grade is None:
        return False
    return product.risk_grade >= MIN_ALLOWED_GRADE[risk_type]


def allowed_range(risk_type: RiskType) -> str:
    lowest = MIN_ALLOWED_GRADE[risk_type]
    return f"{LOWEST_RISK_GRADE}등급" if lowest == LOWEST_RISK_GRADE else f"{lowest}~{LOWEST_RISK_GRADE}등급"


def _exclusion_reason(risk_type: RiskType, product: Product) -> str:
    if product.risk_grade is None:
        return "위험등급 정보 없음"
    return f"상품 위험 {product.risk_grade}등급, {risk_type} 허용 범위({allowed_range(risk_type)}) 밖"


def check_suitability(risk_type: RiskType, products: list[Product]) -> SuitabilityResult:
    allowed: list[Product] = []
    exclusions: list[Exclusion] = []
    for product in products:
        if is_suitable(risk_type, product):
            allowed.append(product)
        else:
            exclusions.append(Exclusion(
                product_id=product.product_id,
                product_name=product.product_name,
                reason=_exclusion_reason(risk_type, product),
                basis=SUITABILITY_BASIS,
            ))
    return SuitabilityResult(allowed=allowed, exclusions=exclusions)
