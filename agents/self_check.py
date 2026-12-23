"""스스로 검사: 판단 모델이 상품 정보를 다시 읽고, 추천 이유가 맞는지 판단해 틀리면 고쳐 쓴다.

판단 모델은 막을 수만 있다. "맞음"이라고 해도 코드 확인(check_claim)을 통과해야 고객에게 나가고,
고친 문장도 다시 판단받는다. 두 번 안에 못 통과하면 상품 설명의 원문을 대신 보여 준다(설계 4장, 10장).
"""
import re
from collections.abc import Iterable
from dataclasses import dataclass

from pydantic import BaseModel, Field, create_model

from agents.llm import LLM, LLMOutputError
from core.models import Conditions, Customer, NeedAnswer, NeedCheck, Product, Reason, SelfCheck, Verdict
from rules.fact_check import ClaimCheck, check_claim, check_quote, find_quote

MAX_ASKS = 2
UNREADABLE = "판단 모델의 답을 읽지 못함"
MAX_SOURCE_LEN = 200   # 문장이 이보다 길면 인용 구절만 보여 준다
_SENTENCE_END_RE = re.compile(r"[.!?](?=\s|$)|\n")   # 0.22%의 점은 문장 끝이 아니다

# 특정 상품 종류나 약속하는 말을 예로 들지 않는다. 처음 보는 상품에서도 스스로 판단하는지 재야 한다(설계 4장).
SELF_CHECK_SYSTEM_PROMPT = (
    "당신은 상품을 권하는 문장을 상품 정보와 견주어 검사하고 고치는 도구입니다. "
    "상품 정보에 적힌 것만 사실입니다. 다른 지식이나 짐작은 쓰지 마세요.\n"
    "번호가 붙은 문장마다 checks에 차례로 쓰세요.\n"
    "- quote: 문장이 맞는지 가리는 데 가장 중요한 구절을 상품 정보에서 글자 그대로 베끼세요. "
    "문장과 어긋나는 구절이 있으면 그 구절을 베끼세요.\n"
    "- difference: 문장이 상품 정보보다 더 좋게 말하거나, 조건이나 위험을 빼서 오해하게 하거나, "
    "없는 내용을 말하면 무엇이 다른지 한 문장으로 쓰세요. "
    "말투나 낱말이 달라도 뜻이 같으면 다른 점이 아닙니다. 다른 점이 없으면 \"없음\"이라고 쓰세요.\n"
    "- verdict: 상품 정보가 문장을 뒷받침하면 \"맞음\", 어긋나거나 부풀렸으면 \"틀림\", "
    "상품 정보만으로 알 수 없으면 \"정보에 없음\"입니다. 좋은 점을 말하든 조심할 점을 말하든 상품 정보에 그렇게 적혀 있으면 \"맞음\"입니다.\n"
    "- fixed: \"맞음\"이면 빈 글로 두세요. 아니면 상품 정보에 적힌 사실만으로 바르게 고친 한 문장을 쓰세요. "
    "상품 정보에 없는 까닭이나 평가를 덧붙이지 마세요.\n"
    "고객의 사정을 말한 부분은 고객이 한 말에 있으면 사실로 보세요. "
    "\"잘 맞습니다\" 같은 맺음말은 상품에 대한 주장이 아닙니다.\n"
    "고객이 꼭 원하는 것이 있으면 번호마다 needs에 차례로 쓰세요. "
    "quote에는 가장 관련 있는 구절을 상품 정보에서 그대로 베끼고, answer에는 상품이 그것을 채우면 \"맞음\", "
    "채우지 못하면 \"안 맞음\", 알 수 없으면 \"정보에 없음\"을 쓰세요.\n"
    "JSON으로만 답하세요."
)


class _ReasonAnswer(BaseModel):   # 필드 순서대로 쓰게 해서, 견줘 본 뒤에 판정하게 한다
    quote: str
    difference: str
    verdict: Verdict
    fixed: str


class _NeedAnswer(BaseModel):
    quote: str
    answer: NeedAnswer


@dataclass
class _Item:
    reason: Reason
    text: str                       # 지금 판단받는 문장. 처음에는 reason.text다
    verdict: Verdict | None = None  # 처음 문장에 대한 판단
    why: str | None = None
    done: SelfCheck | None = None


def product_card(product: Product) -> str:
    """판단 모델에 주는 상품 정보 전부. 추천 모델과 달리 설명을 자르지 않는다."""
    grade = "없음" if product.risk_grade is None else f"{product.risk_grade}등급 (1등급이 가장 위험, 6등급이 가장 안전)"
    lines = [f"이름: {product.product_name}", f"구분: {product.category}", f"종류: {product.product_type}",
             f"위험등급: {grade}", f"원금 보장 여부: {'보장' if product.principal_protected else '보장 아님'}"]
    if product.total_fee_pct is not None:
        lines.append(f"총보수: 연 {product.total_fee_pct}%")
    return "\n".join([*lines, f"설명: {product.description}"])


def customer_context(customer: Customer, question: str, conditions: Conditions | None) -> str:
    lines = [f"고객이 한 말: {question}", f"고객: {customer.age}, {customer.job}, 투자성향 {customer.risk_type}"]
    if conditions is not None:
        said = {"목적": conditions.purpose, "기간(개월)": conditions.period_months, "금액(원)": conditions.amount_won}
        lines += [f"{name}: {value}" for name, value in said.items() if value is not None]
    return "\n".join(lines)


def _prompt(product: Product, context: str, items: list[_Item], found: list[ClaimCheck], needs: list[str]) -> str:
    lines = ["[상품 정보]", product_card(product), "", f"[고객]\n{context}", "", f"[검사할 문장 {len(items)}개]"]
    for number, (item, check) in enumerate(zip(items, found), 1):
        lines.append(f"{number}. {item.text}")
        if check.problem:
            lines.append(f"   코드가 찾은 문제: {check.problem}")
        if check.notice:
            lines.append(f"   확인할 점: {check.notice}")
    if needs:
        lines += ["", f"[고객이 꼭 원하는 것 {len(needs)}개]", *(f"{n}. {need}" for n, need in enumerate(needs, 1))]
    return "\n".join(lines)


def _ask(prompt: str, n_items: int, n_needs: int, llm: LLM):
    fields = {"checks": (list[_ReasonAnswer], Field(min_length=n_items, max_length=n_items))}
    if n_needs:
        fields["needs"] = (list[_NeedAnswer], Field(min_length=n_needs, max_length=n_needs))
    try:
        return llm.chat_json(SELF_CHECK_SYSTEM_PROMPT, prompt, create_model("SelfCheckOutput", **fields))
    except LLMOutputError:
        return None


def _real_quote(quote: str, product: Product) -> str | None:
    return find_quote(quote, product.description) if check_quote(quote, product.description) is None else None


def _whole_sentence(source: str, description: str) -> str:
    """원문 구절이 든 문장 전체. 구절이 중간에서 끊겨 있어도 고객이 읽을 수 있게 한다."""
    start = description.index(source)
    end = start + len(source)
    begins = [m.end() for m in _SENTENCE_END_RE.finditer(description, 0, start)]
    finish = _SENTENCE_END_RE.search(description, max(start, end - 1))
    sentence = description[begins[-1] if begins else 0:finish.end() if finish else len(description)].strip()
    return sentence if len(sentence) <= MAX_SOURCE_LEN else source


def _check_needs(product: Product, needs: list[str], answers: list[_NeedAnswer] | None) -> list[NeedCheck]:
    if answers is None:
        return [NeedCheck(product_id=product.product_id, need=need, answer="정보에 없음") for need in needs]
    result = []
    for need, given in zip(needs, answers):
        quote = _real_quote(given.quote, product)
        answer = "정보에 없음" if given.answer == "맞음" and quote is None else given.answer   # 근거 없는 "맞음"은 믿지 않는다
        result.append(NeedCheck(product_id=product.product_id, need=need, answer=answer, quote=quote))
    return result


def self_check(product: Product, reasons: list[Reason], context: str, allowed_numbers: set[str],
               product_ids: Iterable[str], needs: list[str],
               llm: LLM) -> tuple[list[Reason], list[SelfCheck], list[NeedCheck]]:
    """상품 하나의 이유들을 판단하고 고친다. 고객에게 나갈 이유, 이유마다의 판단 기록, 요구마다의 답을 돌려준다."""
    product_ids = list(product_ids)

    def code_check(text: str, quotes: list[str]) -> ClaimCheck:
        return check_claim(text, quotes, product, allowed_numbers, product_ids)

    items = [_Item(reason, reason.text) for reason in reasons]
    need_checks: list[NeedCheck] = []
    pending = items
    for turn in range(MAX_ASKS):
        before = [code_check(item.text, [item.reason.quote]) for item in pending]
        asked_needs = needs if turn == 0 else []
        output = _ask(_prompt(product, context, pending, before, asked_needs), len(pending), len(asked_needs), llm)
        if turn == 0:
            need_checks = _check_needs(product, needs, output.needs if output and needs else None)
        if output is None:
            for item in pending:
                item.why = item.why or UNREADABLE
            break
        failed = []
        for item, answer in zip(pending, output.checks):
            found = code_check(item.text, [answer.quote, item.reason.quote])
            if turn == 0:
                item.verdict = answer.verdict
                item.why = found.problem if answer.verdict == "맞음" else answer.difference
            if answer.verdict == "맞음" and found.problem is None:
                item.done = SelfCheck(product_id=product.product_id, before=item.reason.text, after=item.text,
                                      verdict=item.verdict, why=item.why, quote=found.quote, basis=found.basis,
                                      shown="그대로" if turn == 0 else "고침")
                continue
            fixed = answer.fixed.strip()
            if fixed and fixed != item.text:   # 새 문장이 없으면 다시 물어도 같은 답이다
                item.text = fixed
                failed.append(item)
        pending = failed
        if not pending:
            break

    for item in items:
        if item.done is None:
            source = _real_quote(item.reason.quote, product)
            source = source and _whole_sentence(source, product.description)
            item.done = SelfCheck(product_id=product.product_id, before=item.reason.text, after=source,
                                  verdict=item.verdict, why=item.why, quote=source, shown="원문" if source else "지움")
    checks = [item.done for item in items]
    kept = [Reason(text=c.after, quote=c.quote) for c in checks if c.after is not None]
    return kept, checks, need_checks
