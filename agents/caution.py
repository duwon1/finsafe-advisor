"""상품마다 늘 보여 주는 주의할 점. 스스로 검사가 틀린 말을 놓쳐도 고객이 위험을 알 수 있게 한다.

원금이 보장되지 않는다는 말은 상품 정보의 칸을 보고 코드가 늘 맨 앞에 넣는다. 그 밖의 주의 문장은 AI가 상품 설명에서 골라 베끼고,
코드는 그 글자가 설명에 있는지만 본다. 다 확인하지 못했으면 그렇다고 알린다.
"""
from pydantic import BaseModel

from agents.llm import LLM, LLMOutputError
from core.models import Product
from rules.fact_check import quote_to_show

NOT_PROTECTED = "원금이 보장되지 않는 상품입니다."
READ_THE_DOCUMENT = "유의 사항을 모두 확인하지 못했습니다. 상품 설명서를 반드시 읽어 주세요."
MAX_LEN = 400   # 이보다 길면 문장이 아니라 설명을 통째로 베낀 것이다

CAUTION_SYSTEM_PROMPT = (
    "당신은 상품 설명에서 고객이 돈을 넣기 전에 꼭 알아야 할 주의 문장을 찾는 도구입니다. 칸마다 알맞은 문장 하나를 찾아 쓰세요.\n"
    "- lose_money: 넣은 돈을 잃거나 덜 돌려받을 수 있다고 알리는 문장\n"
    "- leave_early: 중간에 그만두거나 돈을 찾으면 무엇을 내거나 덜 받는지 알리는 문장\n"
    "- not_protected: 예금자보호 같은 보호를 받지 못한다고 알리는 문장\n"
    "- can_change: 이율, 수익, 조건이 나중에 달라질 수 있다고 알리는 문장\n"
    "문장은 상품 설명에서 첫 글자부터 마침표까지 그대로 베끼세요. 줄이 바뀌어 끊긴 낱말은 이어서 쓰세요. "
    "새로 지어 쓰거나 줄여 쓰지 마세요. 그런 문장이 없는 칸은 빈 글로 두세요.\n"
    "JSON으로만 답하세요."
)


class _Cautions(BaseModel):   # 한꺼번에 고르게 하니 빠뜨렸다. 물을 것을 칸으로 정해 둔다
    lose_money: str
    leave_early: str
    not_protected: str
    can_change: str


class Cautions(BaseModel):
    lines: list[str]             # 고객에게 보일 주의할 점
    loss: str | None = None      # 그 가운데 돈을 잃을 수 있다고 알리는 문장. 이해 확인 질문을 만들 때 쓴다


def find_cautions(product: Product, llm: LLM) -> Cautions:
    fixed = [] if product.principal_protected else [NOT_PROTECTED]
    try:
        told = llm.chat_json(CAUTION_SYSTEM_PROMPT, f"[상품 설명]\n{product.description}", _Cautions)
    except LLMOutputError:
        return Cautions(lines=[*fixed, READ_THE_DOCUMENT])
    picked = {name: quote_to_show(text, product.description, short=True) for name, text in told if text.strip()}
    found = {name: text for name, text in picked.items() if text and len(text) <= MAX_LEN}
    missed = [READ_THE_DOCUMENT] if len(found) < len(picked) else []
    return Cautions(lines=[*fixed, *{"".join(text.split()): text for text in found.values()}.values(), *missed], loss=found.get("lose_money"))
