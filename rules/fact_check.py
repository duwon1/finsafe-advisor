"""사실 검증: 추천 문장의 인용과 숫자를 상품 정보와 대조한다."""
import re
from decimal import Decimal

from core.models import Product

# 공백 정리 후 글자 수. 짧은 인용은 아무 상품에나 들어 있어서 근거가 못 된다.
MIN_QUOTE_LEN = 10

_NUMBER_RE = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")


def _normalize_number(raw: str) -> str:
    return format(Decimal(raw.replace(",", "")).normalize(), "f")


def extract_numbers(text: str) -> list[str]:
    return [_normalize_number(m) for m in _NUMBER_RE.findall(text)]


def _collapse_whitespace(text: str) -> str:
    return " ".join(text.split())


def check_quote(quote: str, description: str) -> str | None:
    quote = _collapse_whitespace(quote)
    if len(quote) < MIN_QUOTE_LEN:
        return "인용이 너무 짧음"
    if quote not in _collapse_whitespace(description):
        return "인용이 상품 정보에 없음"
    return None


def check_numbers(text: str, product: Product, allowed_numbers: set[str]) -> str | None:
    known = set(extract_numbers(product.description)) | allowed_numbers
    for number in extract_numbers(text.replace(product.product_name, "")):
        if number not in known:
            return f"숫자가 상품 정보와 다름: {number}"
    return None
