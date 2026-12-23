"""판단 기록의 단계를 고객이 읽는 말로 옮긴다. 화면은 이 글을 그대로 보여 주기만 한다."""
from collections.abc import Callable

from app.chat import STEP_ANSWER, STEP_CHOICE
from app.decision_log import (
    STEP_APPROVAL, STEP_EXTRACT, STEP_FACT, STEP_NEEDS, STEP_RECOMMEND, STEP_RETRIEVE, STEP_RISK, STEP_SELF_CHECK, STEP_SUITABILITY, LogEntry)

NOT_IN_PRODUCT = "상품 정보에 없어서 답하지 않음"
TITLES = {STEP_RISK: "투자성향", STEP_EXTRACT: "읽은 조건", STEP_SUITABILITY: "투자성향에 맞는 등급만 남김",
          STEP_RETRIEVE: "상품 검색 (RAG)", STEP_RECOMMEND: "AI가 상품을 고름", STEP_NEEDS: "꼭 원하는 것", STEP_SELF_CHECK: "AI가 자기 말을 다시 검사",
          STEP_FACT: "근거 확인", STEP_ANSWER: "질문에 답하고 다시 검사", STEP_CHOICE: "고객이 고른 상품", STEP_APPROVAL: "고객 승인"}
RISK_WORDS = {"높게": "위험을 감수함", "낮게": "안전하게"}


def period(months: int) -> str:
    years, rest = divmod(months, 12)
    return " ".join(part for part in (f"{years}년" if years else "", f"{rest}개월" if rest else "") if part) or "0개월"


def money(won: int) -> str:
    if won < 10000 or won % 10000:
        return f"{won:,}원"
    eok, man = divmod(won // 10000, 10000)
    return " ".join(part for part in (f"{eok}억" if eok else "", f"{man:,}만" if man else "") if part) + " 원"


def _conditions(found: dict) -> str:
    parts = [found.get("purpose"), period(found["period_months"]) if found.get("period_months") else None,
             money(found["amount_won"]) if found.get("amount_won") else None, found.get("product_type"),
             RISK_WORDS.get(found.get("risk_preference"))]
    return ", ".join(part for part in parts if part) or "읽은 조건 없음"


def _search(detail: dict) -> tuple[str, str]:
    stated = [word for key, word in (("product_type", "상품 종류"), ("risk_preference", "위험 정도")) if detail[key] is not None]
    note = "투자성향에 맞는 상품 가운데 말씀하신 조건에 맞는 것을 먼저, 그다음 말씀과 뜻이 비슷한 순서로 찾았어요."
    if stated:
        fits = sum(m == len(stated) for m in detail["matched"])
        note += f" 찾은 {len(detail['shortlist'])}개 가운데 말씀하신 {'와 '.join(stated)}에 맞는 것은 {fits}개예요."
    return f"{detail['searched']:,}개에서 {len(detail['shortlist'])}개를 찾음", note


def step_view(entry: LogEntry, names: dict[str, str], join: Callable[[str], str] = str) -> dict:
    """names는 상품 번호에서 이름을 찾는 표, join은 설명의 줄을 잇는 함수다."""
    text, note, checks = entry.result, entry.basis, []
    if entry.step == STEP_EXTRACT and "conditions" in entry.detail:
        text = _conditions(entry.detail["conditions"])
    elif entry.step == STEP_RETRIEVE and "searched" in entry.detail:
        text, note = _search(entry.detail)
    elif entry.step in (STEP_SELF_CHECK, STEP_ANSWER):
        text = names.get(entry.detail.get("product_id"), "")
        checks = [{key: check[key] for key in ("before", "after", "why", "shown")} for check in entry.detail.get("checks", [])]
        checks = [{**check, "after": check["after"] and join(check["after"])} for check in checks]
        note = note if checks else NOT_IN_PRODUCT
    return {"title": TITLES.get(entry.step, entry.step), "text": text, "note": note, "checks": checks}
