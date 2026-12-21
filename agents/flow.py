"""위험 성향 확인 → 조건 추출 → 적합성 검사 → 추천 → 사실 검증 → 판단 기록을 잇는 LangGraph 흐름."""

from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from agents.extractor import FOLLOW_UP_MESSAGE, condition_numbers, extract_conditions, needs_more_info
from agents.llm import LLM, LLMOutputError
from agents.recommender import recommend
from app.decision_log import (
    STEP_EXTRACT,
    STEP_FACT,
    STEP_RECOMMEND,
    STEP_RISK,
    STEP_SUITABILITY,
    DecisionLog,
)
from core.models import (
    Conditions,
    ConsultResult,
    Customer,
    DroppedRecommendation,
    Exclusion,
    Product,
    Recommendation,
    RemovedSentence,
    Status,
)
from rules.fact_check import FACT_CHECK_BASIS, extract_numbers, fact_check
from rules.suitability import SUITABILITY_BASIS, check_suitability

DIAGNOSIS_MESSAGE = "투자성향 진단 결과가 없어 추천할 수 없습니다. 먼저 투자성향 진단을 받아 주세요."
NO_SUITABLE_MESSAGE = "고객님의 투자성향에 맞는 후보 상품이 없습니다."
NO_GROUNDED_MESSAGE = "근거를 확인할 수 있는 추천이 없습니다. 상담 직원에게 문의해 주세요."
ERROR_MESSAGE = "AI 응답을 해석하지 못했습니다. 다시 시도해 주세요."


class FlowState(TypedDict, total=False):
    customer: Customer
    question: str
    candidates: list[Product]
    log: DecisionLog
    status: Status
    message: str | None
    conditions: Conditions
    allowed: list[Product]
    exclusions: list[Exclusion]
    selected: list[Recommendation]
    kept: list[Recommendation]
    removed_sentences: list[RemovedSentence]
    dropped: list[DroppedRecommendation]


def _dump(items) -> list[dict]:
    return [item.model_dump() for item in items]


def _end(state: FlowState) -> str:
    return END if "status" in state else "next"


def build_graph(llm: LLM):
    def check_risk(state: FlowState) -> dict:
        risk_type = state["customer"].risk_type
        if risk_type is None:
            state["log"].add(STEP_RISK, "진단 없음", detail={"risk_type": None})
            return {"status": "진단 요청", "message": DIAGNOSIS_MESSAGE}
        state["log"].add(STEP_RISK, risk_type, detail={"risk_type": risk_type})
        return {}

    def extract(state: FlowState) -> dict:
        try:
            conditions = extract_conditions(state["question"], llm)
        except LLMOutputError:
            state["log"].add(STEP_EXTRACT, "오류")
            return {"status": "오류", "message": ERROR_MESSAGE}
        dumped = conditions.model_dump()
        count = sum(v is not None for v in dumped.values())
        state["log"].add(STEP_EXTRACT, f"조건 {count}개", detail={"conditions": dumped})
        if needs_more_info(conditions):
            return {"conditions": conditions, "status": "추가 질문", "message": FOLLOW_UP_MESSAGE}
        return {"conditions": conditions}

    def suitability(state: FlowState) -> dict:
        result = check_suitability(state["customer"].risk_type, state["candidates"])
        state["log"].add(
            STEP_SUITABILITY,
            f"허용 {len(result.allowed)}건, 제외 {len(result.exclusions)}건",
            basis=SUITABILITY_BASIS,
            detail={"allowed": [p.product_id for p in result.allowed],
                    "exclusions": _dump(result.exclusions)},
        )
        update = {"allowed": result.allowed, "exclusions": result.exclusions}
        if not result.allowed:
            update.update(status="추천 없음", message=NO_SUITABLE_MESSAGE)
        return update

    def select(state: FlowState) -> dict:
        try:
            selected = recommend(state["customer"], state["question"], state["conditions"],
                                 state["allowed"], llm)
        except LLMOutputError:
            state["log"].add(STEP_RECOMMEND, "오류")
            return {"status": "오류", "message": ERROR_MESSAGE}
        state["log"].add(STEP_RECOMMEND, f"추천 {len(selected)}건",
                         detail={"recommended": [r.product_id for r in selected]})
        return {"selected": selected}

    def verify(state: FlowState) -> dict:
        # 고객 나이("60대")도 흐름이 추천 프롬프트에 넣은 값이라 틀린 숫자가 아니다
        numbers = (condition_numbers(state["question"], state["conditions"])
                   | set(extract_numbers(state["customer"].age)))
        result = fact_check(state["selected"], state["allowed"], numbers)
        state["log"].add(
            STEP_FACT,
            f"통과 {len(result.kept)}건, 지운 문장 {len(result.removed_sentences)}건, "
            f"뺀 추천 {len(result.dropped)}건",
            basis=FACT_CHECK_BASIS,
            detail={"kept": _dump(result.kept),
                    "removed_sentences": _dump(result.removed_sentences),
                    "dropped": _dump(result.dropped)},
        )
        update = {"kept": result.kept, "removed_sentences": result.removed_sentences,
                  "dropped": result.dropped}
        if result.kept:
            state["log"].approval = "대기"
            update.update(status="추천", message=None)
        else:
            update.update(status="추천 없음", message=NO_GROUNDED_MESSAGE)
        return update

    graph = StateGraph(FlowState)
    graph.add_node("check_risk", check_risk)
    graph.add_node("extract", extract)
    graph.add_node("suitability", suitability)
    graph.add_node("select", select)
    graph.add_node("verify", verify)
    graph.add_edge(START, "check_risk")
    for source, target in [("check_risk", "extract"), ("extract", "suitability"),
                           ("suitability", "select"), ("select", "verify")]:
        graph.add_conditional_edges(source, _end, {"next": target, END: END})
    graph.add_edge("verify", END)
    return graph.compile()


def consult(customer: Customer, question: str, candidates: list[Product], llm: LLM) -> ConsultResult:
    log = DecisionLog(customer_id=customer.customer_id, question=question)
    state = build_graph(llm).invoke(
        {"customer": customer, "question": question, "candidates": candidates, "log": log})
    return ConsultResult(
        status=state["status"],
        customer_id=customer.customer_id,
        question=question,
        conditions=state.get("conditions"),
        exclusions=state.get("exclusions", []),
        recommendations=state.get("kept", []),
        removed_sentences=state.get("removed_sentences", []),
        dropped=state.get("dropped", []),
        message=state.get("message"),
        log=log.model_dump(),
    )
