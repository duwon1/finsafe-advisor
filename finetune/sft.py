"""학습 글의 모양과 이유 문장의 엄격한 검사.

프롬프트는 채점기(eval.score.score_item)가 보내는 글과 한 글자도 다르면 안 된다. 채점 코드는 지문에 들어 있어
고칠 수 없으므로 같은 입력을 여기서 따로 만들고, 테스트가 둘이 같은지 본다.

지금 쓰는 모델의 학습 자료는 커밋 af6e87b까지의 fact_check(약속하는 말의 낱말 규칙이 있던 때)로 걸렀다. 지금 다시 만들면 똑같지 않다.
"""
import json
import re
import unicodedata
from collections.abc import Iterable
from difflib import SequenceMatcher

from pydantic import BaseModel

from agents.recommender import DESCRIPTION_LIMIT, build_recommend_prompt
from core.models import Conditions, Customer, Product, Reason, Recommendation
from eval.exam import ExamItem
from rules.fact_check import fact_check, find_quote
from rules.suitability import check_suitability

ANSWER_END = "<|im_end|>"

MIN_TEXT_LEN = 15
MAX_TEXT_LEN = 200
# 고객에게 할 말이 아니라 프롬프트나 답 형식을 가리키는 말
BANNED_WORDS = ("JSON", "quote", "product_id", "상품 설명", "상품 ID")   # 띄어쓰기와 대소문자를 무시한다
SPACED_BANNED_WORDS = ("후보", "정답")   # 띄어쓰기를 지킨다: "가입 후 보수"는 후보가 아니다
# 이유를 쓰는 모델은 정답 상품만 본다. 후보 전체 앞에서 거짓일 수 있는 비교와, 옆 상품을 가리키는 말이다.
OTHER_PRODUCT_WORDS = (
    "앞서소개", "앞서말한", "앞서권", "앞서추천", "앞서설명", "이미정해", "함께권해",
    "위상품", "앞의상품", "이상품들", "두상품", "세상품", "네상품", "첫번째상품", "두번째상품", "둘중", "셋중",
    "다른상품", "다른펀드", "타상품", "타펀드", "나머지상품", "상품중에", "중에서가장", "가운데가장",
    "가장낮", "가장적은", "가장적게", "가장적어", "가장높", "가장많은", "가장안전", "가장안정", "가장저렴", "가장작은",
    "제일낮", "제일적은", "제일적게", "제일적어", "제일높", "제일많", "제일안전", "제일안정", "제일저렴", "비교하면", "비해")
GLUED_PRODUCT_WORDS = ("상품중에서", "상품가운데", "상품중가장")   # "금융상품 중에서"처럼 앞말에 붙어도 잡는다
CHAT_MARKER = "<|"   # 대화 틀의 특수 표시가 시작하는 글자

COPY_BLOCK = 3          # 이보다 짧게 겹친 글자는 우연으로 본다
COPY_RATIO = 0.5        # 이유 글자 중 인용에서 가져온 몫
COPY_SPAN_RATIO = 0.6   # 이유 글자 중 설명 한 곳에서 이어서 가져온 몫

_LIST_MARKER_RE = re.compile(r"[-*•·]|\d+[.)](?!\d)")   # "0.15%"로 시작하는 문장은 번호가 아니다
# 띄어쓰기는 무시하되 낱말 첫머리에서만 찾는다. "준비해", "절세 상품"은 비교가 아니다.
_OTHER_PRODUCT_RES = [
    *(re.compile(r"(?<![0-9A-Za-z가-힣])" + r"\s*".join(word)) for word in OTHER_PRODUCT_WORDS),
    *(re.compile(r"\s*".join(word)) for word in (*GLUED_PRODUCT_WORDS, "에비해"))]
# 최상급과 견주는 말. 이유를 쓰는 모델은 다른 후보를 못 봤으므로 인용에 없는 한 근거가 없다.
# "가장 걱정하시는"처럼 고객의 마음을 말한 것은 괜찮다.
_CUSTOMER_MIND = r"(?!(?:많이|크게|먼저)?\s*(?:걱정|우려|중요|중시|원하|바라|필요|신경|강조))"
_COMPARISON_RES = [re.compile(r"(?<![가-힣])" + word) for word in (
    r"가장\s+" + _CUSTOMER_MIND, r"제일\s+" + _CUSTOMER_MIND, r"최고(?:의|\s*수준)", r"최적(?:의|입니다|화된)", r"상대적으로",
    r"더욱?\s*(?:낮|높|적은|적게|적어|많|큰|크|안전|안정|유리|저렴)", r"(?!(?:무엇|그)보다)[가-힣]+보다\s")]
# 알려야 할 위험이지 권하는 까닭이 아닌 구절. 보장되지 않는다는 말은 뒤에 무엇이 붙어도 위험 안내다.
_NOT_GUARANTEED_RE = re.compile(
    r"(?:원금|수익)[^.]{0,15}(?:보장|보전|보호)[^.]{0,8}(?:않|아니|아닙|못)"
    r"|비\s*보장|원금[^.]{0,10}잃"
    r"|예금자\s*보호[^.]{0,25}(?:않|아니|아닙|못|제외)"
    r"|(?:결과|손익|손실|책임)[^.]{0,15}(?:투자자|가입자|고객)(?:에게|의)[^.]{0,10}(?:귀속|책임)")
_LOSS_RE = re.compile(
    r"손실[^.]{0,12}(?:발생할|발생\s*가능|입을|볼\s*수|생길)"
    r"|손실\s*(?:위험|가능성|우려)[^.]{0,6}(?:있|존재|크|큰|큽|높[은습아])")
_LESS_LOSS_RE = re.compile(r"손실[^.]{0,25}(?:줄|낮|제한|방어|최소|완화|관리|막)")   # 위험을 낮춘다는 것은 상품의 특징이다
_NEXT_SENTENCE_RE = re.compile(r"[.!?]\s")
_MARKDOWN = ("**", "`", "#")


class SftExample(BaseModel):
    item_id: str
    prompt: str
    answer: str


def render_prompt(system: str, user: str) -> str:
    """Ollama가 생각 모드를 끄고 모델에 보내는 글. Ollama는 글마다 앞뒤 공백을 지운다."""
    return (f"<|im_start|>system\n{system.strip()}<|im_end|>\n"
            f"<|im_start|>user\n{user.strip()}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n")


def exam_user_prompt(item: ExamItem, conditions: Conditions, by_id: dict[str, Product]) -> str:
    """score_item이 이 문항에 보내는 user 글."""
    customer = Customer(customer_id="exam", label="평가", gender="언급 없음", age="언급 없음",
                        job="언급 없음", risk_type=item.risk_type)
    allowed = check_suitability(item.risk_type, [by_id[pid] for pid in item.candidate_ids]).allowed
    return build_recommend_prompt(customer, item.question, conditions, allowed)


def _quoted(text: str) -> str:
    return json.dumps(text, ensure_ascii=False)


def _format_recommendation(recommendation: Recommendation) -> str:
    reasons = ",\n".join(f'        {{"text": {_quoted(r.text)}, "quote": {_quoted(r.quote)}}}'
                         for r in recommendation.reasons)
    return ("    {\n"
            f'      "product_id": {_quoted(recommendation.product_id)},\n'
            f'      "reasons": [\n{reasons}\n      ]\n'
            "    }")


def format_answer(recommendations: list[Recommendation]) -> str:
    """지금 모델이 쓰는 JSON 모양 그대로: 이유 하나가 한 줄이다."""
    body = ",\n".join(_format_recommendation(r) for r in recommendations)
    return f'{{\n  "recommendations": [\n{body}\n  ]\n}}'


def reason_key(text: str) -> str:
    """중복을 볼 때 쓰는 글: 공백을 뺀다. reason_problem의 seen에는 이 값을 넣는다."""
    return "".join(text.split())


def _letters(text: str) -> str:
    """공백과 문장부호, 기호를 뺀 글. 숫자와 글자는 남긴다."""
    return "".join(ch for ch in text if not ch.isspace() and unicodedata.category(ch)[0] not in "PS")


def _is_copy(text: str, quotes: tuple[str, ...], visible: str) -> bool:
    """이유가 인용이나 보이는 설명을 옮겨 적은 것인지. 자기 문장 안에 짧은 구절을 넣은 것은 괜찮다."""
    letters = _letters(text)
    if not letters:
        return True   # 부호뿐인 글에는 자기 말이 없다

    def shared(other: str) -> list[int]:
        matcher = SequenceMatcher(None, letters, _letters(other), autojunk=False)
        return [block.size for block in matcher.get_matching_blocks()]

    return (any(sum(size for size in shared(quote) if size >= COPY_BLOCK) / len(letters) >= COPY_RATIO
                for quote in quotes)
            or max(shared(visible)) / len(letters) >= COPY_SPAN_RATIO)


def _has_banned_word(text: str, ids: list[str]) -> bool:
    squeezed = reason_key(text).lower()
    return (any(word in text for word in SPACED_BANNED_WORDS)
            or any(reason_key(word).lower() in squeezed for word in (*ids, *BANNED_WORDS)))


def _points_at_other_products(text: str, source: str) -> bool:
    """이유의 인용에도 있는 말은 설명서의 표현이라 괜찮다."""
    return any(pattern.search(text) and not pattern.search(source) for pattern in _OTHER_PRODUCT_RES)


def _ends_politely(text: str) -> bool:
    """"요."나 "습니다/합니다/입니다."로 끝나는지. "아니다."처럼 니다 앞에 ㅂ 받침이 없으면 반말이다."""
    if text.endswith("니다."):
        before = text[-4:-3]
        return "가" <= before <= "힣" and (ord(before) - ord("가")) % 28 == 17   # 17번째 받침이 ㅂ
    return text.endswith("요.")


def _is_one_plain_sentence(text: str) -> bool:
    return (text == text.strip() and len(text.splitlines()) == 1
            and not _NEXT_SENTENCE_RE.search(text) and not _LIST_MARKER_RE.match(text)
            and not any(mark in text for mark in _MARKDOWN)
            and _ends_politely(text))


def reason_problem(reason: Reason, product: Product, allowed_numbers: set[str],
                   product_ids: Iterable[str], seen: set[str]) -> str | None:
    """학습 자료에 넣을 수 없는 이유면 처음 걸린 사유의 이름을, 괜찮으면 None을 돌려준다.

    product_ids: 프롬프트에 보인 후보 상품 ID. seen: 이미 쓴 이유들의 reason_key. 여기서는 고치지 않는다.
    """
    text = reason.text
    ids = list(dict.fromkeys([*product_ids, product.product_id]))
    # 채점 때처럼 다른 후보의 ID 속 숫자를 틀린 숫자로 세지 않게, ID마다 상품 자리를 채워 준다.
    candidates = [product.model_copy(update={"product_id": pid}) for pid in ids]
    kept = fact_check([Recommendation(product_id=product.product_id, reasons=[reason])],
                      candidates, allowed_numbers).kept
    if not kept:
        return "사실 검증"
    source = kept[0].reasons[0].quote   # find_quote가 돌려준 원문 구절
    # 보이는 부분만으로 찾아도 같은 구절이 나와야 통째로 보이는 것이다.
    visible = product.description[:DESCRIPTION_LIMIT]
    if find_quote(reason.quote, visible) != source:
        return "안 보이는 인용"
    if _NOT_GUARANTEED_RE.search(source) or (_LOSS_RE.search(source) and not _LESS_LOSS_RE.search(source)):
        return "위험 안내"
    if not MIN_TEXT_LEN <= len(text) <= MAX_TEXT_LEN:
        return "길이"
    if _is_copy(text, (reason.quote, source), visible):
        return "베낌"
    if _has_banned_word(text, ids) or any(CHAT_MARKER in part for part in (text, reason.quote, source)):
        return "금지 낱말"
    if _points_at_other_products(text, source):
        return "다른 상품"
    if any(pattern.search(text) and not pattern.search(source) for pattern in _COMPARISON_RES):
        return "근거 없는 비교"
    if not _is_one_plain_sentence(text):
        return "문장 모양"
    if reason_key(text) in seen:
        return "중복"
    return None
