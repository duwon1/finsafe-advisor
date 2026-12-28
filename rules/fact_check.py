"""사실 검증: 추천 문장의 인용과 숫자를 상품 정보와 대조한다. 값이 정해진 것만 본다. 문장의 뜻은 판단 모델이 가린다(agents/self_check.py)."""
import re
from collections.abc import Iterable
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


# 인용을 대조할 때 무시하는 글자: 공백과 따옴표 여섯 개. 다른 글자는 하나도 봐주지 않는다.
_QUOTE_MARKS = "\"'\u201c\u201d\u2018\u2019"


def _is_ignored(ch: str) -> bool:
    return ch.isspace() or ch in _QUOTE_MARKS


def _is_number_separator(text: str, i: int) -> bool:
    """text[i]가 "1.5", "3,000"처럼 숫자 사이에 낀 점이나 쉼표인지."""
    return 0 < i < len(text) - 1 and text[i] in ".," and text[i - 1].isdigit() and text[i + 1].isdigit()


def _cuts_number(text: str, edge: int) -> bool:
    """text[edge] 바로 앞에서 자르면 숫자 하나가 둘로 갈리는지."""
    if not 0 < edge < len(text):
        return False
    return (text[edge - 1].isdigit() and text[edge].isdigit()
            or _is_number_separator(text, edge - 1) or _is_number_separator(text, edge))


def _match_span(quote: str, description: str) -> tuple[int, int] | None:
    """띄어쓰기와 따옴표를 무시하고, 숫자를 자르지 않는 첫 자리의 원문 시작과 끝을 찾는다."""
    needle = "".join(ch for ch in quote if not _is_ignored(ch))
    if not needle:
        return None
    # 무시하지 않는 글자만 모으고, 각 글자가 원문 어디에 있었는지 적어 둔다.
    kept = [(i, ch) for i, ch in enumerate(description) if not _is_ignored(ch)]
    hay = "".join(ch for _, ch in kept)
    pos = hay.find(needle)
    while pos >= 0:
        start = kept[pos][0]
        end = kept[pos + len(needle) - 1][0] + 1
        if not _cuts_number(description, start) and not _cuts_number(description, end):
            return start, end
        pos = hay.find(needle, pos + 1)
    return None


def find_quote(quote: str, description: str) -> str | None:
    """인용을 찾아 설명 원문의 구절을 돌려준다. 없으면 None. 낱말이나 숫자가 잘렸으면 끝까지 넓힌다."""
    span = _match_span(quote, description)
    if span is None:
        return None
    start, end = span
    while start > 0 and (description[start - 1].isalnum() or _is_number_separator(description, start - 1)):
        start -= 1
    while end < len(description) and (description[end].isalnum() or _is_number_separator(description, end)):
        end += 1
    # 인용이 따옴표로 시작하고 원문의 바로 앞 글자도 따옴표면 그 따옴표까지 포함한다.
    if quote.lstrip()[:1] in _QUOTE_MARKS and start > 0 and description[start - 1] in _QUOTE_MARKS:
        start -= 1
    return description[start:end]


def check_quote(quote: str, description: str) -> str | None:
    if len(_collapse_whitespace(quote)) < MIN_QUOTE_LEN or not any(not _is_ignored(c) for c in quote):
        return "인용이 너무 짧음"
    span = _match_span(quote, description)
    if span is None:
        return "인용이 상품 정보에 없음"
    if len(_collapse_whitespace(description[span[0]:span[1]])) < MIN_QUOTE_LEN:   # 따옴표로 늘린 길이는 세지 않는다
        return "인용이 너무 짧음"
    return None


MAX_REACH = 200   # 구절 앞이나 뒤로 이만큼 안에 마침표가 없으면 문장이 아니라 표나 목록으로 본다


def _ends_sentence(description: str, i: int) -> bool:
    """i번째 글자가 문장을 끝내는 마침표(물음표, 느낌표)인지. 줄이 바뀌며 "0."과 "22%"로 갈라진 숫자의 점은 세지 않는다."""
    after = description[i + 1:].lstrip()[:1]
    return description[i] in ".!?" and not (description[i - 1:i].isdigit() and after.isdigit())


def _sentence_start(description: str, start: int) -> int:
    for i in range(start - 1, max(-1, start - 1 - MAX_REACH), -1):
        if _ends_sentence(description, i):
            head = description[i + 1:start]
            return start - len(head.lstrip(" \t\r\n)]\"'\u201d\u2019"))   # 앞 문장을 닫는 괄호나 따옴표는 두고 온다
    return start if start > MAX_REACH else 0


def _sentence_end(description: str, end: int) -> int:
    if description[end - 1] in ".!?":
        return end
    for i in range(end, min(len(description), end + MAX_REACH)):
        if _ends_sentence(description, i):
            return i + 1
    return end if end + MAX_REACH < len(description) else len(description)


def _one_line(text: str) -> str:
    """줄이 바뀐 글을 한 줄로 잇는다. 구절과 맞닿은 쪽의 띄어쓰기는 남긴다."""
    if "\n" not in text:
        return text
    return (" " if text[:1].isspace() else "") + _collapse_whitespace(text) + (" " if text[-1:].isspace() else "")


def quote_to_show(quote: str, description: str, short: bool = False) -> str | None:
    """고객에게 보일 원문: 인용한 구절이 든 문장을 처음부터 마침표까지. 설명에 없으면 None.

    한국어는 부정이 문장 끝에 온다. AI가 "보호되지만"에서 끊어 베껴도 뜻이 뒤집혀 나가지 않게 끝까지 넓힌다.
    앞이 잘리면 "금리가 오르면" 같은 조건이 빠지므로 처음까지도 넓힌다.
    실제 설명은 PDF에서 뽑아 낱말 중간에서 줄이 바뀐다. 구절 안이 끊겨 있으면 AI가 이어서 베낀 띄어쓰기를 쓴다.
    short: 근거로 치기에는 짧은 구절도 받는다.
    """
    if _match_span(quote, description) is None or not short and check_quote(quote, description) is not None:
        return None
    part = find_quote(quote, description)
    start = description.index(part)
    end = start + len(part)
    head, tail = description[_sentence_start(description, start):start], description[end:_sentence_end(description, end)]
    if "\n" in part:
        same = [ch for ch in quote if not _is_ignored(ch)] == [ch for ch in part if not _is_ignored(ch)]
        part = _collapse_whitespace(quote if same else part)
    return (_one_line(head) + part + _one_line(tail)).strip()


def check_numbers(text: str, product: Product, allowed_numbers: set[str],
                  product_ids: Iterable[str] = ()) -> str | None:
    """product_ids: 후보 상품 ID. 흐름이 프롬프트에 넣은 것이라 "F-002"의 2는 숫자로 보지 않는다."""
    known = set(extract_numbers(product.description)) | allowed_numbers
    text = text.replace(product.product_name, "")
    for product_id in product_ids:
        text = text.replace(product_id, "")
    for number in extract_numbers(text):
        if number not in known:
            return f"숫자가 상품 정보와 다름: {number}"
    return None


FACT_CHECK_BASIS = "금융소비자보호법 제19조 제3항"

_HANJA_RE = re.compile("[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")


def hanja_in(text: str) -> bool:
    return bool(_HANJA_RE.search(text))


def has_hanja(text: str, product: Product) -> bool:
    return hanja_in(text.replace(product.product_name, ""))


class ClaimCheck(BaseModel):
    problem: str | None = None   # 있으면 내보내지 않는다
    quote: str | None = None     # 상품 설명에서 찾은 근거. 고객에게 보일 글


def check_claim(text: str, quotes: list[str], product: Product, allowed_numbers: set[str],
                product_ids: Iterable[str] = (), need_quote: bool = True) -> ClaimCheck:
    """문장 하나를 근거 구절들과 견준다. 스스로 검사(agents/self_check.py)가 쓴다."""
    sources = [shown for quote in quotes if (shown := quote_to_show(quote, product.description))]
    if need_quote and not sources:
        return ClaimCheck(problem=check_quote(quotes[0], product.description) if quotes else "인용이 상품 정보에 없음")
    # 위험등급과 보수, 그 밖의 칸은 설명 글에 없어도 상품 정보에 있다
    fields = {number for value in (product.risk_grade, product.total_fee_pct, *product.details.values()) if value is not None
              for number in extract_numbers(str(value))}
    quoted = {number for source in sources for number in extract_numbers(source)}   # 줄이 바뀌며 갈라진 숫자를 AI가 이어서 베낀 것
    problem = check_numbers(text, product, allowed_numbers | fields | quoted, product_ids) or ("한자 섞임" if has_hanja(text, product) else None)
    return ClaimCheck(quote=sources[0] if sources else None, problem=problem)


class FactCheckResult(BaseModel):
    kept: list[Recommendation]
    removed_sentences: list[RemovedSentence]
    dropped: list[DroppedRecommendation]


def _check_reason(reason: Reason, product: Product, allowed_numbers: set[str],
                  product_ids: Iterable[str]) -> str | None:
    problem = check_quote(reason.quote, product.description)
    if problem:
        return problem
    problem = check_numbers(reason.text, product, allowed_numbers, product_ids)
    if problem:
        return problem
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
            problem = _check_reason(reason, product, allowed_numbers, by_id)
            if problem:
                removed.append(RemovedSentence(product_id=rec.product_id, text=reason.text, reason=problem))
            else:
                source = find_quote(reason.quote, product.description)
                good.append(reason.model_copy(update={"quote": source}))
        if good:
            kept.append(Recommendation(product_id=rec.product_id, reasons=good))
        else:
            dropped.append(DroppedRecommendation(product_id=rec.product_id, reason="남은 근거 문장 없음"))
    return FactCheckResult(kept=kept, removed_sentences=removed, dropped=dropped)
