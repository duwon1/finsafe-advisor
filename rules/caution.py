"""상품마다 늘 보여 주는 주의 문장. 상품 설명에서 코드가 뽑는다.

스스로 검사는 추천 모델의 틀린 말 18개 중 3개를 놓쳤다(docs/process/2026-12-23-real-chat-trial.md). 놓쳐도 고객이 위험을 알 수 있게 한다.
"""
import re

from core.lines import split_sentences
from core.models import Product

NOT_PROTECTED = "원금이 보장되지 않는 상품이에요."
_CAUTION_RE = re.compile(
    "손실|손해|잃|(?:원금|보험료)보다|적게 받|(?:받지|돌려받지|채우지) 못|(?:보장|보호|지급)[되하]지|대상[이은]? ?아[니닙]|환급금이 없"   # 돈을 잃거나 못 받는 일
    "|해지하|해약하|중도환매|환매수수료로|만기 전에"                                                                                # 중간에 뺄 때
    "|(?:바꿀|바뀔|달라질|오를) 수 있")                                                                                              # 나중에 바뀌는 것


_LOSS_RE = re.compile("손실|손해|잃|원금|보험료보다|적게 받|(?:받지|돌려받지) 못|보호되지|보장되지|환급금이 없")
_WHOLE_RE = re.compile(r"(?:다|요)\.?$")   # 표에서 뽑혀 문장이 아닌 토막은 보여 주지 않는다


def _says(pattern: re.Pattern, sentence: str) -> bool:
    """줄이 바뀐 자리가 낱말 안일 수도, 낱말 사이일 수도 있다."""
    return any(pattern.search(sentence.replace("\n", gap)) for gap in ("", " "))


def cautions(product: Product) -> list[str]:
    found = [s for s in split_sentences(product.description) if _says(_CAUTION_RE, s) and _WHOLE_RE.search(s)]
    if product.principal_protected or any(_says(_LOSS_RE, s) for s in found):
        return found
    return [NOT_PROTECTED, *found]
