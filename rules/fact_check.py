"""사실 검증: 추천 문장의 인용과 숫자를 상품 정보와 대조한다."""
import re
from decimal import Decimal

from pydantic import BaseModel

from core.models import (
    DroppedRecommendation,
    Product,
    Reason,
    Recommendation,
    RemovedSentence,
)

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


FACT_CHECK_BASIS = "금융소비자보호법 제19조 제3항"

# 출처: 금융소비자보호법 제19조 제3항 — "불확실한 사항에 대하여 단정적 판단을 제공하거나
# 확실하다고 오인하게 할 소지가 있는 내용"을 알리는 것을 금지한다.
# 조사(이/은/을/가/도/만/까지)와 띄어쓰기가 달라도 잡는다. 목록 순서대로 처음 걸린 이름을 돌려준다.
_PARTICLE = r"\s*(?:(?:[이은을가도만]|까지)\s*)?"
_BANNED: list[tuple[str, re.Pattern[str]]] = [
    ("원금 보장", re.compile(rf"원금{_PARTICLE}보장")),
    ("수익 보장", re.compile(rf"수익(?:률)?{_PARTICLE}보장")),
    ("확정 수익", re.compile(rf"수익(?:률)?{_PARTICLE}확정|확정\s*수익")),
    ("손실 없음", re.compile(rf"손실{_PARTICLE}없")),
    ("무조건", re.compile(r"무조건")),
    ("반드시 수익", re.compile(r"반드시\s*수익")),
    ("절대 안전", re.compile(r"절대\s*안전")),
]
# 부정형 위험 고지("원금이 보장되지 않습니다")는 금지 표현이 아니다.
_NEGATION_RE = re.compile("않|없|안\\s*[\ub3fc-\ub433]")
_NEGATION_WINDOW = 6
_GUARANTEE_NAMES = {"원금 보장", "수익 보장"}

_HANJA_RE = re.compile("[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")


def _is_negated(text: str, match: re.Match[str]) -> bool:
    return bool(_NEGATION_RE.search(text[match.end():match.end() + _NEGATION_WINDOW]))


def find_banned(text: str, product: Product) -> str | None:
    for name, pattern in _BANNED:
        if name == "원금 보장" and product.principal_protected:
            continue
        for match in pattern.finditer(text):
            if name in _GUARANTEE_NAMES and _is_negated(text, match):
                continue
            return name
    return None


def has_hanja(text: str, product: Product) -> bool:
    return bool(_HANJA_RE.search(text.replace(product.product_name, "")))


class FactCheckResult(BaseModel):
    kept: list[Recommendation]
    removed_sentences: list[RemovedSentence]
    dropped: list[DroppedRecommendation]


def _check_reason(reason: Reason, product: Product, allowed_numbers: set[str]) -> str | None:
    problem = check_quote(reason.quote, product.description)
    if problem:
        return problem
    problem = check_numbers(reason.text, product, allowed_numbers)
    if problem:
        return problem
    banned = find_banned(reason.text, product)
    if banned:
        return f"금지 표현: {banned}"
    if has_hanja(reason.text, product):
        return "한자 섞임"
    return None


def fact_check(
    recommendations: list[Recommendation],
    products: list[Product],
    allowed_numbers: set[str],
) -> FactCheckResult:
    by_id = {p.product_id: p for p in products}
    kept: list[Recommendation] = []
    removed: list[RemovedSentence] = []
    dropped: list[DroppedRecommendation] = []
    for rec in recommendations:
        product = by_id.get(rec.product_id)
        if product is None:
            dropped.append(DroppedRecommendation(product_id=rec.product_id, reason="후보에 없는 상품"))
            continue
        good: list[Reason] = []
        for reason in rec.reasons:
            problem = _check_reason(reason, product, allowed_numbers)
            if problem:
                removed.append(RemovedSentence(product_id=rec.product_id, text=reason.text, reason=problem))
            else:
                good.append(reason)
        if good:
            kept.append(Recommendation(product_id=rec.product_id, reasons=good))
        else:
            dropped.append(DroppedRecommendation(product_id=rec.product_id, reason="남은 근거 문장 없음"))
    return FactCheckResult(kept=kept, removed_sentences=removed, dropped=dropped)
