"""AI에게 보여 주는 상품 정보와, AI가 댄 근거를 거기서 찾는 일."""
from core.models import Product
from rules.fact_check import quote_to_show


def _fields(product: Product) -> dict[str, str]:
    """자료에 더 적힌 칸. 한 칸은 한 줄로 만든다. 줄이 바뀐 곳에서 잘리면 "없음" 뒤의 "단, …"이 빠진 채 근거가 된다."""
    return {label: " ".join(value.split()) for label, value in product.details.items() if value.strip()}


def product_card(product: Product) -> str:
    """상품 정보 전부. 추천 모델과 달리 설명을 자르지 않는다."""
    grade = "없음" if product.risk_grade is None else f"{product.risk_grade}등급 (1등급이 가장 위험, 6등급이 가장 안전)"
    lines = [f"이름: {product.product_name}", f"구분: {product.category}", f"종류: {product.product_type}",
             f"위험등급: {grade}", f"원금 보장 여부: {'보장' if product.principal_protected else '보장 아님'}"]
    if product.total_fee_pct is not None:
        lines.append(f"총보수: 연 {product.total_fee_pct}%")
    lines += [f"{label}: {value}" for label, value in _fields(product).items()]
    return "\n".join([*lines, f"설명: {product.description}"])


def source_of(quote: str, product: Product) -> str | None:
    """AI가 댄 근거의 원문. 상품 설명의 문장이거나, 상품 정보의 칸 하나를 통째로 댄 것이다.

    위험등급은 뒤의 괄호 설명을 빼고 대도 된다. 다른 칸은 "보장 아님"을 "보장"으로 자르면 뜻이 뒤집히므로 통째로 대야 한다.
    자료에 더 적힌 칸(details)은 이름 없이 값만 통째로 대도 된다. 값이 같은 칸이 둘이면 어느 칸인지 알 수 없어 받지 않는다.
    공시처럼 칸의 글이 길면 설명 글과 똑같이, 댄 구절이 든 문장을 처음부터 끝까지 보여 준다. 이때도 맞는 칸이 하나일 때만 받는다.
    """
    grade, fields = "위험등급: ", _fields(product)
    said = "".join(quote.split())
    if not said:
        return None
    same = [f"{label}: {value}" for label, value in fields.items() if said in ("".join(value.split()), "".join(f"{label}:{value}".split()))]
    if len(same) == 1:
        return same[0]
    described = quote_to_show(quote, product.description)
    if described:
        return described
    parts = [f"{label}: {shown}" for label, value in fields.items() if (shown := quote_to_show(quote.removeprefix(f"{label}:"), value))]
    if parts:
        return parts[0] if len(parts) == 1 else None
    return next(
        (line for line in product_card(product).splitlines()
         if quote.strip() == line or line.startswith(grade) and quote.strip() == line.split(" (")[0]), None)
