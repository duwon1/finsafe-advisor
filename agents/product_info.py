"""AI에게 보여 주는 상품 정보와, AI가 댄 근거를 거기서 찾는 일."""
from core.models import Product
from rules.fact_check import quote_to_show


def product_card(product: Product) -> str:
    """상품 정보 전부. 추천 모델과 달리 설명을 자르지 않는다."""
    grade = "없음" if product.risk_grade is None else f"{product.risk_grade}등급 (1등급이 가장 위험, 6등급이 가장 안전)"
    lines = [f"이름: {product.product_name}", f"구분: {product.category}", f"종류: {product.product_type}",
             f"위험등급: {grade}", f"원금 보장 여부: {'보장' if product.principal_protected else '보장 아님'}"]
    if product.total_fee_pct is not None:
        lines.append(f"총보수: 연 {product.total_fee_pct}%")
    return "\n".join([*lines, f"설명: {product.description}"])


def source_of(quote: str, product: Product) -> str | None:
    """AI가 댄 근거의 원문. 상품 설명의 문장이거나, 상품 정보의 칸 하나를 통째로 댄 것이다.

    위험등급은 뒤의 괄호 설명을 빼고 대도 된다. 다른 칸은 "보장 아님"을 "보장"으로 자르면 뜻이 뒤집히므로 통째로 대야 한다.
    """
    grade = "위험등급: "
    return quote_to_show(quote, product.description) or next(
        (line for line in product_card(product).splitlines()
         if quote.strip() == line or line.startswith(grade) and quote.strip() == line.split(" (")[0]), None)
