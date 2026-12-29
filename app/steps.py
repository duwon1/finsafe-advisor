"""판단 기록의 단계를 고객이 읽는 말로 옮긴다. 화면은 이 글을 그대로 보여 주기만 한다."""
from app.chat import STEP_ANSWER, STEP_CHOICE, STEP_COMPARE, STEP_QUIZ
from core.decision_log import (
    STEP_APPROVAL, STEP_CAUTION, STEP_EXTRACT, STEP_FACT, STEP_NEEDS, STEP_RECOMMEND, STEP_RETRIEVE, STEP_RISK, STEP_SELF_CHECK, STEP_SUITABILITY, LogEntry)

FOUND_IN = {"상품 정보": "상품 정보에서 찾음", "금융 상식": "금융 상식을 묻는 질문", "추천한 까닭": "조건에 맞는 점을 보여 줌", "없음": "상품 정보에 없음",
            "답할 수 없음": "상품 정보로 답할 수 없는 질문", "어느 상품인지 모름": "어느 상품인지 다시 확인", "못 읽음": "AI의 답을 읽지 못함", "일반 상식": "일반 금융 상식으로 답함", "공공기관 글": "공공기관 글에서 찾음", "AI 의견": "AI가 자료를 보고 의견을 말함"}
TITLES = {STEP_RISK: "투자성향", STEP_EXTRACT: "원하는 조건", STEP_SUITABILITY: "위험등급 확인",
          STEP_RETRIEVE: "상품 검색", STEP_RECOMMEND: "AI 추천", STEP_NEEDS: "꼭 필요한 조건", STEP_SELF_CHECK: "답변 다시 확인",
          STEP_FACT: "근거 확인", STEP_CAUTION: "주의할 점", STEP_COMPARE: "상품 비교", STEP_ANSWER: "답변", STEP_QUIZ: "손실 위험 확인", STEP_CHOICE: "선택한 상품", STEP_APPROVAL: "선택 확인"}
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
    return ", ".join(part for part in parts if part) or "입력한 조건 없음"


def _search(detail: dict) -> tuple[str, str]:
    stated = [word for key, word in (("product_type", "상품 종류"), ("risk_preference", "위험 정도")) if detail[key] is not None]
    note = "투자성향에 맞는 상품 가운데 요청하신 조건과 가까운 순서로 검색했습니다."
    if stated:
        fits = sum(m == len(stated) for m in detail["matched"])
        note += f" 찾은 {len(detail['shortlist'])}개 중 {fits}개가 요청하신 {'와 '.join(stated)}에 맞습니다."
    return f"{detail['searched']:,}개 중 {len(detail['shortlist'])}개 찾음", note


def _names(ids: list[str], names: dict[str, str]) -> str:
    return ", ".join(names.get(product_id, product_id) for product_id in ids)


def _dropped(detail: dict) -> str | None:
    return f"근거를 찾지 못한 문장 {detail['dropped']}개는 제외했습니다." if detail["dropped"] else None


def step_view(entry: LogEntry, names: dict[str, str]) -> dict:
    """names는 상품 번호에서 이름을 찾는 표다."""
    text, note, checks = entry.result, entry.basis, []
    if entry.step == STEP_EXTRACT and "conditions" in entry.detail:
        text = _conditions(entry.detail["conditions"])
    elif entry.step == STEP_RETRIEVE and "searched" in entry.detail:
        text, note = _search(entry.detail)
    elif entry.step == STEP_SELF_CHECK:
        text = names.get(entry.detail.get("product_id"), "")
        checks = [{key: check[key] for key in ("before", "after", "why", "shown")} for check in entry.detail.get("checks", [])]
    elif entry.step == STEP_RECOMMEND and entry.detail.get("recommended"):
        text = _names(entry.detail["recommended"], names)
    elif entry.step == STEP_CAUTION:
        text = f"{names.get(entry.detail.get('product_id'), '')}: {text}"
    elif entry.step == STEP_COMPARE:
        text, note = _names(entry.detail["products"], names), _dropped(entry.detail)
    elif entry.step == STEP_ANSWER:
        text, note = FOUND_IN[entry.result], _dropped(entry.detail)
    return {"title": TITLES.get(entry.step, entry.step), "text": text, "note": note, "checks": checks}
