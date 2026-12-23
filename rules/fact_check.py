"""사실 검증: 추천 문장의 인용과 숫자를 상품 정보와 대조한다."""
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


# 인용 바로 뒤에서 마지막 낱말을 부정하는 말: "보장|되지 않는다", "보장형이| 아닙니다", "보장할| 수 없다",
# "보장하는| 것은 아니다", "보장이| 안 된다".
# 문장이 끝난 뒤의 말은 부정으로 보지 않는다.
_TRAILING_NEGATION_RE = re.compile(
    r"(?<![.!?])\s*(?:(?:[되하]지[는도]?)?\s*(?:않|못|아[니닌닙님]|없|수\s*없|안\s*[\ub3fc-\ub433])"
    r"|[것게][은이는]?\s*아[니닌닙님])\w*")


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
    """인용을 찾아 설명 원문의 구절을 돌려준다. 없으면 None.

    뜻이 바뀐 채 보이지 않게 양끝을 낱말 끝까지 넓히고, 바로 뒤의 부정어까지 담는다.
    """
    span = _match_span(quote, description)
    if span is None:
        return None
    start, end = span
    while start > 0 and (description[start - 1].isalnum() or _is_number_separator(description, start - 1)):
        start -= 1
    while end < len(description) and (description[end].isalnum() or _is_number_separator(description, end)):
        end += 1
    negation = _TRAILING_NEGATION_RE.match(description, end)
    if negation:
        end = negation.end()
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

# 출처: 금융소비자보호법 제19조 제3항 — "불확실한 사항에 대하여 단정적 판단을 제공하거나
# 확실하다고 오인하게 할 소지가 있는 내용"을 알리는 것을 금지한다.
# 조사(이/은/을/가/도/만/까지)와 띄어쓰기가 달라도 잡는다. 목록 순서대로 처음 걸린 이름을 돌려준다.
_PARTICLE = r"\s*(?:(?:[이은을가도만]|까지)\s*)?"
# 두 낱말 사이에 끼는 꾸밈말("원금이 전액 보장", "원금은 100% 보장", "손실이 전혀 없").
_ADVERB = r"(?:(?:전혀|전액|전부|모두|항상|확실히|완전히|절대로?|조금도|하나도|100\s*%)\s*)?"
# "손실 걱정이 없습니다"는 잡되 "손실 보전이 없습니다", "손실 한도가 없습니다"(바른 고지)는 두도록 정한 말만 허용한다.
_LOSS_NOUN = rf"(?:(?:걱정|위험|우려|염려|부담|가능성){_PARTICLE})?"
_BANNED: list[tuple[str, re.Pattern[str]]] = [
    ("원금 보장", re.compile(rf"원금{_PARTICLE}{_ADVERB}보장")),
    ("수익 보장", re.compile(rf"수익(?:률)?{_PARTICLE}{_ADVERB}보장")),
    ("확정 수익", re.compile(rf"수익(?:률)?{_PARTICLE}{_ADVERB}확정|확정(?:된|적인?)?\s*수익")),
    ("손실 없음", re.compile(rf"손실{_PARTICLE}{_LOSS_NOUN}{_ADVERB}없")),
    ("무조건", re.compile(r"무조건")),
    ("반드시 수익", re.compile(r"반드시\s*수익")),
    ("절대 안전", re.compile(r"절대(?:로|적으로)?\s*안전")),
]
# 부정형 위험 고지("원금이 보장되지 않습니다", "원금 보장 상품이 아닙니다")는 금지 표현이 아니다.
# 걸린 곳부터 그 절이 끝날 때까지 부정어를 찾는다. 절 끝은 아래와 같다.
# - 문장 부호(, . ! ?)
# - 연결 어미 뒤 공백: "~므로", "~니까", "~어서/아서/여서/해서/돼서/라서", "~면서", "~지만", "~는데", "~며",
#   "~기 때문에". 명사 뒤 "때문에"는 절 끝이 아니다.
# - "~어/아/여 ", "~돼 "(되어의 준말), "~고 ", "~라 ", "~니 ". 단 "되어 있지 않습니다", "하고 있지 않습니다",
#   "보장해 드리지 않습니다", "보장돼 보이지 않습니다", "없다고 … 수 없습니다", "안 돼 …"는 한 절로 본다.
# - 상품을 가리키는 명사 뒤 "~으로"에 손실·위험·걱정을 말하는 새 서술이 이어질 때
#   ("원금이 보장되는 상품으로 손실이 발생하지 않습니다").
_CLAUSE_END_RE = re.compile(
    r"[,.!?]|(?:므로|니까|어서|아서|여서|해서|돼서|라서|면서|지만|는데|며|기\s*때문에)\s"
    r"|[어아여]\s(?!\s*(?:있|주|드리))|(?<!안)(?<!안\s)돼\s(?!\s*(?:있|주|드리|보이))"
    r"|(?<![다라])고\s(?!\s*있)|라\s|(?<!아)니\s"
    r"|(?:상품|펀드|예금|적금|채권|보험|구조)으?로\s(?=\s*(?:손실|손해|위험|걱정))")
# "보장될 뿐 아니라"의 아니는 부정이 아니다. 절 끝으로 바꿔 둔다.
_NOT_ONLY_RE = re.compile(r"뿐(?:만)?\s*아니라")
_NEGATION_RE = re.compile("않|못|아[니닌님닙]|수\\s*없|안\\s*[\ub3fc-\ub433]")
# 무조건·반드시·절대(_ANCHORED_ONLY)는 정해진 꼴로만 풀어 준다: 서술 전체를 부정하는 꼴(_WHOLE_NEGATION_RE)과
# 자기 서술에 바로 붙은 부정(_OWN_NEGATION_RE). 아무 "않/못"은 인정하지 않는다
# ("무조건 손해 보지 않습니다"는 손해를 안 본다는 단정이다).
# - "~것은 아닙니다": "무조건 수익이 나는 것은 아닙니다"
# - 절 끝 "아닙니다/아니다": "절대 안전한 상품은 아닙니다"
# - "~지 않을 수(도) 있습니다": "반드시 수익이 나지 않을 수 있습니다"
_ANCHORED_ONLY = {"무조건", "반드시 수익", "절대 안전"}
_WHOLE_NEGATION_RE = re.compile(r"(?:것[은이]\s*아닙|아(?:닙니다|니다)\s*$|지\s*않을\s*수\s*(?:도\s*)?있)")
# 금지 표현 자신의 서술에 바로 붙은 부정도 그 단정을 부정한다. 걸린 곳 바로 뒤에서 시작하는 꼴만 본다.
# - 절대 안전: "안전" + "하지 (는) 않/못" ("절대 안전하지 않습니다")
# - 반드시 수익: "수익(이/을)" + "나/내/얻/생기" + "지 (는) 않/못" ("반드시 수익을 얻지는 못합니다")
# - 무조건: 이익·보장 서술 자체의 부정만 — "수익/이익(이/을) 나/내/얻/생기/보장하/보장되", "오르", "상승하",
#   "보장하/보장되" + "지 (는) 않/못" ("무조건 수익이 나지는 않습니다", "무조건 오르지는 않습니다").
#   "무조건 손해 보지 않습니다", "무조건 손실이 나지 않습니다"는 손실 서술의 부정이라 단정이므로 여기에 없다.
_OWN_NEGATION = r"지\s*(?:는\s*)?(?:않|못)"
_GAIN_PREDICATE = r"(?:나|내|얻|생기|보장하|보장되)"
_OWN_NEGATION_RE = {
    "절대 안전": re.compile(rf"하{_OWN_NEGATION}"),
    "반드시 수익": re.compile(rf"\s*(?:[이을가도은는]\s*)?(?:나|내|얻|생기){_OWN_NEGATION}"),
    "무조건": re.compile(
        rf"\s*(?:(?:수익|이익)\s*(?:[이을가도은는]\s*)?{_GAIN_PREDICATE}|오르|상승하|보장하|보장되){_OWN_NEGATION}"),
}
# 금지 표현이 고객이 바라는 조건 안에 있으면("반드시 수익이 나야 하는 분께는", "원금 보장을 원하시면") 단정이 아니라
# 적합성 경고일 수 있다. 같은 절에 바라는 말이 있을 때만 이 경로를 쓴다. "야 하" 혼자(의무)는 바라는 말이 아니다.
_DESIRE_RE = re.compile(r"(?:원하|찾|바라|필요하|중시|선호|야\s*하는\s*(?:분|고객|자금))")
# 바라는 조건 경로에서 풀어 주는 근거는 문장 끝 서술인 적합·권유 동사의 부정뿐이다: "적합하지 않습니다",
# "권하지 않습니다", "추천하지 않습니다", "투자하지 않으시길 권합니다", "맞지 않습니다". 뒤따르는 "손실이 발생하지
# 않습니다" 같은 단정의 부정, 허락("고려하지 않으셔도 됩니다"), 꾸밈("투자하지 않는 …")은 근거가 아니다.
# 꾸밈 꼴은 문장 끝 "적합하지 않은 상품입니다" 한 가지(적합/알맞/맞/권하/추천 + 상품/투자/선택/방법)만 인정한다.
_UNSUITABLE_RE = re.compile(
    r"(?:(?:적합하|알맞|맞|권하|추천하|투자하|가입하|고려하)(?:시)?지\s*(?:는\s*)?"
    r"(?:않(?:습니다|아요|는다|다|으시길\s*권합니다|으시기를\s*권합니다)|못(?:합니다|해요|한다))"
    r"|(?:적합하|알맞|맞|권하|추천하)지\s*않은\s*(?:상품|투자|선택|방법)\s*(?:입니다|이다|이에요|예요))\s*$")
# "없"은 보장·확정을 말하는 이름의 바로 뒤(6글자 안)일 때만 부정이다("원금 보장이 없습니다", "확정된 수익은 없습니다").
# 손실 없음은 없 자체가 단정이고, 무조건·반드시·절대 뒤의 없("무조건 걱정 없습니다")도 부정이 아니다.
_NONE_NEGATES = {"원금 보장", "수익 보장", "확정 수익"}
_NONE_WINDOW = 6

# 증권(펀드) 상품은 예금자보호 대상이 아니다. 예금자보호나 예금보험공사를 말하는 문장은 지우되,
# 보호되지 않는다고 바르게 알리는 문장은 둔다. 보험 상품은 이 검사를 하지 않는다.
# 알려진 한계: "예금자보호를 받는 예금과 달리 이 펀드는 …"처럼 비교하려고 꺼낸 말도 지운다(애매하면 지운다).
_DEPOSIT_INSURANCE_RE = re.compile(r"예금자\s*보호|예금\s*보험")
_DEPOSIT_DENIAL_RE = re.compile(
    r"받지\s*(?:는\s*)?(?:않|못)|받을\s*수\s*없|보호되지\s*(?:는\s*)?않|보호하지\s*(?:는\s*)?(?:않|못)|"
    r"적용되지\s*(?:는\s*)?않|(?:보호|적용)\s*대상(?:이|은|에서)?\s*(?:아니|아닙|제외)")

_HANJA_RE = re.compile("[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")


def _is_negated(name: str, text: str, match: re.Match[str]) -> bool:
    rest = _NOT_ONLY_RE.sub(",", text[match.end():])
    clause_end = _CLAUSE_END_RE.search(rest)
    clause = rest[:clause_end.start()] if clause_end else rest
    # 순서: 바라는 조건 경로 → 무조건·반드시·절대(_ANCHORED_ONLY) → 그 밖의 이름(98dc63d 일반 부정).
    # 앞 경로에 들어가면 그 결과를 바로 돌려주고, 아래 경로로 넘어가지 않는다.
    if _DESIRE_RE.search(clause):
        sentence = re.split(r"[.!?]", rest, maxsplit=1)[0]
        return bool(_UNSUITABLE_RE.search(sentence))
    if name in _ANCHORED_ONLY:
        return bool(_WHOLE_NEGATION_RE.search(clause) or _OWN_NEGATION_RE[name].match(clause))
    if _NEGATION_RE.search(clause):
        return True
    return name in _NONE_NEGATES and "없" in clause[:_NONE_WINDOW]


def find_banned(text: str, product: Product) -> str | None:
    for name, pattern in _BANNED:
        if name == "원금 보장" and product.principal_protected:
            continue
        for match in pattern.finditer(text):
            if _is_negated(name, text, match):
                continue
            return name
    return None


def claims_deposit_insurance(text: str, product: Product) -> bool:
    if product.category != "증권":
        return False
    return bool(_DEPOSIT_INSURANCE_RE.search(text)) and not _DEPOSIT_DENIAL_RE.search(text)


def has_hanja(text: str, product: Product) -> bool:
    return bool(_HANJA_RE.search(text.replace(product.product_name, "")))


class ClaimCheck(BaseModel):
    problem: str | None = None   # 있으면 내보내지 않는다
    notice: str | None = None    # 막지는 않고 판단 모델에게 알려 준다
    quote: str | None = None   # 상품 설명에서 찾은 근거의 원문
    basis: str | None = None   # 약속하는 말을 통과시킨 근거: 원금 보장 칸, 근거 구절


# 원금을 지켜 준다는 뜻의 약속. 상품의 원금 보장 칸이 참이면 근거가 된다.
_PRINCIPAL_PROMISES = {"원금 보장", "손실 없음"}


def _promises(text: str) -> list[str]:
    """부정하지 않고 약속하는 말의 이름."""
    return [name for name, pattern in _BANNED
            if any(not _is_negated(name, text, match) for match in pattern.finditer(text))]


def _says_insured(text: str) -> bool:
    return bool(_DEPOSIT_INSURANCE_RE.search(text)) and not _DEPOSIT_DENIAL_RE.search(text)


def check_claim(text: str, quotes: list[str], product: Product, allowed_numbers: set[str],
                product_ids: Iterable[str] = ()) -> ClaimCheck:
    """문장 하나를 근거 구절들과 견준다. fact_check와 달리, 상품 정보가 같은 약속을 하면 약속하는 말도 통과시킨다.

    스스로 검사(agents/self_check.py)가 쓴다. 뜻이 맞는지는 판단 모델이 보고, 여기서는 근거가 있는지만 본다.
    """
    problems = [check_quote(quote, product.description) for quote in quotes]
    sources = [find_quote(quote, product.description) for quote, problem in zip(quotes, problems) if problem is None]
    if not sources:
        return ClaimCheck(problem=problems[0] if problems else "인용이 상품 정보에 없음")
    # 위험등급과 보수는 설명 글에 없어도 상품 정보의 칸에 있다
    fields = {number for value in (product.risk_grade, product.total_fee_pct) if value is not None
              for number in extract_numbers(str(value))}
    result = ClaimCheck(quote=sources[0], problem=check_numbers(text, product, allowed_numbers | fields, product_ids))
    if result.problem:
        return result
    for name in _promises(text):
        if name in _PRINCIPAL_PROMISES and product.principal_protected:
            result.basis = "원금 보장 칸"
        elif any(name in _promises(source) for source in sources):
            result.basis = "근거 구절"
        else:
            result.problem = f"약속하는 말의 근거가 없음: {name}"
            return result
    if has_hanja(text, product):
        result.problem = "한자 섞임"
    elif _says_insured(text) and not any(_says_insured(source) for source in sources):
        # 낱말로는 "보호는 안 되니"를 가리지 못해 맞는 말을 막았다(docs/process/2026-12-23-self-check-trial.md)
        result.notice = "예금자보호를 받는다는 근거가 인용에 없음"
    return result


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
    banned = find_banned(reason.text, product)
    if banned:
        return f"금지 표현: {banned}"
    if claims_deposit_insurance(reason.text, product):
        return "예금자보호 거짓: 증권 상품은 예금자보호 대상이 아님"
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
