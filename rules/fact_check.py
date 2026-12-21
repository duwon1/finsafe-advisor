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


def check_quote(quote: str, description: str) -> str | None:
    quote = _collapse_whitespace(quote)
    if len(quote) < MIN_QUOTE_LEN:
        return "인용이 너무 짧음"
    if quote not in _collapse_whitespace(description):
        return "인용이 상품 정보에 없음"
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
# "손실이 날 일이 없습니다", "원금을 잃을 일이 없습니다", "절대 손해 보지 않습니다"도 손실이 없다는 단정이다.
_LOSS_OTHER = (r"(?:손실|손해)[이가을를도]?\s*(?:날|볼|생길|발생할)\s*일[이은도]?\s*없"
               r"|원금[을이도]?\s*잃을\s*일[이은도]?\s*없"
               r"|절대(?:로)?\s*(?:손실|손해)[이가을를도]?\s*(?:나|보|생기|발생하)지\s*않")
# "손실이 없도록", "손실이 날 일이 없도록 분산 투자합니다"는 목적을 말할 뿐 단정이 아니다.
_NOT_PURPOSE = r"(?!도록)"
_BANNED: list[tuple[str, re.Pattern[str]]] = [
    ("원금 보장", re.compile(rf"원금{_PARTICLE}{_ADVERB}보장")),
    ("수익 보장", re.compile(rf"수익(?:률)?{_PARTICLE}{_ADVERB}보장")),
    ("확정 수익", re.compile(rf"수익(?:률)?{_PARTICLE}{_ADVERB}확정|확정(?:된|적인?)?\s*수익")),
    ("손실 없음", re.compile(rf"(?:손실{_PARTICLE}{_LOSS_NOUN}{_ADVERB}없|{_LOSS_OTHER}){_NOT_PURPOSE}")),
    ("무조건", re.compile(r"무조건")),
    ("반드시 수익", re.compile(r"반드시\s*수익")),
    ("절대 안전", re.compile(r"절대(?:로|적으로)?\s*안전")),
]
# 부정형 위험 고지("원금이 보장되지 않습니다", "원금 보장 상품이 아닙니다")는 금지 표현이 아니다.
# 걸린 곳부터 그 절이 끝날 때까지 부정어를 찾는다. 절 끝은 아래와 같다.
# - 문장 부호(, . ! ?)
# - 연결 어미 뒤 공백: "~므로", "~니까", "~어서/아서/여서/해서/돼서/라서", "~면서", "~지만", "~는데", "~며",
#   "~기 때문에", "~덕분에". 명사 뒤 "때문에"("원금 보장 때문에 … 고르시면 안 됩니다")는 절 끝이 아니다.
#   "원금이 보장되며 이자가 지급되는 예금 상품이 아닙니다"처럼 "~며"가 "… 상품이 아닙니다"의 꾸밈말을 잇는 문장은
#   한 절이다.
# - "~어/아/여 ", "~돼 "(되어의 준말), "~고 ", "~라 ", "~니 ". 단 "되어 있지 않습니다", "하고 있지 않습니다",
#   "보장해 드리지 않습니다", "없다고 … 수 없습니다", "안 돼 …"는 한 절로 본다.
# - 상품을 가리키는 명사 뒤 "~으로"에 손실·위험·걱정을 말하는 새 서술이 이어질 때("보장되는 상품으로 손실이 나지
#   않습니다"). "안전성", "위험성", "위험 등급", "손실 보전", "손실 한도"는 새 서술이 아니다. "원금 보장 상품으로 볼 수
#   없습니다"처럼 뒤 동사가 "~으로"를 받는 고지, "… 상품으로 안전하다고 오해하시면 안 됩니다"처럼 "~다고" 뒤의 부정,
#   "… 상품으로 위험이 전혀 없는 것은 아닙니다"처럼 판단 전체를 부정하는 고지는 한 절로 둔다.
#   "법으로", "제대로" 같은 다른 "~로"는 절 끝이 아니다.
_CLAUSE_END_RE = re.compile(
    r"[,.!?]|(?:므로|니까|어서|아서|여서|해서|돼서|라서|면서|지만|는데|기\s*때문에|덕분에)\s"
    r"|며\s(?![^.!?,]*(?:상품|것)[은이]?\s*아[니닌님닙])"
    r"|[어아여]\s(?!\s*(?:있|주|드리))|(?<!안)(?<!안\s)돼\s(?!\s*(?:있|주|드리))"
    r"|(?<![다라])고\s(?!\s*있)|라\s|(?<!아)니\s"
    r"|(?:상품|펀드|예금|적금|채권|보험|구조)으?로\s"
    r"(?=\s*(?:손실|손해|위험|걱정|우려|염려)(?!성|\s*(?:등급|보전|한도)))"
    r"(?![^.!?]*(?:[다라]고\s[^.!?]*(?:않|못|안\s*[돼-됳]|수\s*없)|것[은이]\s*아[니닌님닙]))")
# "보장될 뿐 아니라"의 아니는 부정이 아니다. 절 끝으로 바꿔 둔다.
_NOT_ONLY_RE = re.compile(r"뿐(?:만)?\s*아니라")
# "보장된다고 보기 어렵습니다", "보장된다는 보장은 없습니다"도 보장을 부정한다.
_NEGATION_RE = re.compile(
    "않|못|아[니닌님닙]|수\\s*없|안\\s*[\ub3fc-\ub433]|고\\s*\\S*기\\s*어렵|보장[은이]?\\s*없")
# 무조건·반드시·절대는 서술 전체를 부정할 때만 풀어 준다("무조건 수익이 나는 것은 아닙니다",
# "무조건 안전하다고 할 수 없습니다", "무조건 수익이 나지는 않습니다", "무조건 믿으시면 안 됩니다",
# "반드시 수익이 난다고 보장하지 않습니다", "무조건 수익을 보장하지 못합니다", "반드시 수익이 나지 않을 수도
# 있습니다", "반드시 수익이 난다는 보장은 없습니다", "무조건 수익이 나는 상품은 없습니다").
# "무조건 손해 보지 않습니다", "무조건 손해 안 봅니다"는 "손해를 안 본다"는 단정이므로 잡는다.
_WHOLE_ONLY = {"무조건", "반드시 수익", "절대 안전"}
_WHOLE_NEGATION_RE = re.compile(
    "아[니닌님닙]|수\\s*(?:는\\s*)?없|지(?:는|만은)\\s*않|고\\s*\\S*기\\s*어렵|안\\s*[\ub3fc-\ub433]"
    "|[다라]고\\s.*(?:않|못)|(?:보장|확정)\\S*지\\s*(?:않|못)|지\\s*않을\\s*수\\s*(?:도\\s*)?있"
    "|보장[은이]?\\s*없|(?:상품|것|투자)[은는이가]\\s*없")
# 단 "절대 안전하지 않습니다"는 안전 자체를 부정하는 위험 고지다.
_UNSAFE_RE = re.compile(r"하지\s*(?:는\s*)?(?:않|못)")
# "반드시 수익이 나야 하는 분께는 적합하지 않습니다", "원금 보장을 원하시면 … 권하지 않습니다"처럼 금지 표현이
# 고객이 바라는 것을 말하면 단정이 아니다. 이때는 문장 끝까지 보통 부정어를 찾는다.
_DESIRE_RE = re.compile(r"원하|찾으|찾는|바라|필요하|중시|선호|야\s*(?:하|할|한)")
# "원금 보장 상품과 달리", "원금이 보장되는 (일반) 예금과 달리 …"처럼 금지 표현이 견주는 명사를 꾸밀 때만 견주는
# 말로 본다. "원금 보장이 예금과 달리 확실합니다"(조사 뒤), "원금이 보장돼 주식과 달리 …"(끝난 절 뒤)는 단정이고,
# 무조건·반드시·절대에는 이 예외가 없다.
_CONTRAST_RE = re.compile(
    r"(?:\s+|(?![은는]\s)[^\s,.]*[는은된한인던진운]\s+(?:[^\s,.]*[^\s,.은는이가을를도만]\s+)?)"
    r"[^\s,.]+?[과와]는?\s*(?:달리|다르게)")
# "없"은 보장·확정을 말하는 이름의 바로 뒤(6글자 안)일 때만 부정이다("원금 보장이 없습니다", "확정된 수익은 없습니다").
# 손실 없음은 없 자체가 단정이고, 무조건·반드시·절대 뒤의 없("무조건 걱정 없습니다")도 부정이 아니다.
_NONE_NEGATES = {"원금 보장", "수익 보장", "확정 수익"}
_NONE_WINDOW = 6

_HANJA_RE = re.compile("[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")


def _is_negated(name: str, text: str, match: re.Match[str]) -> bool:
    rest = _NOT_ONLY_RE.sub(",", text[match.end():])
    clause_end = _CLAUSE_END_RE.search(rest)
    clause = rest[:clause_end.start()] if clause_end else rest
    if _DESIRE_RE.search(clause):
        return bool(_NEGATION_RE.search(re.split(r"[.!?]", rest, maxsplit=1)[0]))
    if name in _WHOLE_ONLY:
        if name == "절대 안전" and _UNSAFE_RE.match(rest):
            return True
        return bool(_WHOLE_NEGATION_RE.search(clause))
    if _CONTRAST_RE.match(clause) or _NEGATION_RE.search(clause):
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


def has_hanja(text: str, product: Product) -> bool:
    return bool(_HANJA_RE.search(text.replace(product.product_name, "")))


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
                good.append(reason)
        if good:
            kept.append(Recommendation(product_id=rec.product_id, reasons=good))
        else:
            dropped.append(DroppedRecommendation(product_id=rec.product_id, reason="남은 근거 문장 없음"))
    return FactCheckResult(kept=kept, removed_sentences=removed, dropped=dropped)
