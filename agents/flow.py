"""위험 성향 확인 → 조건 추출 → 적합성 검사 → 추천 → 사실 검증 → 판단 기록을 잇는 LangGraph 흐름.

판단 모델(judge_llm)을 넘기면 사실 검증 대신 스스로 검사(agents/self_check.py)를 쓴다.
pick_only를 켜면 이유를 쓰지 않고 번호로만 고른다(agents/picker.py). 고객 화면이 이 길을 쓴다. 채점(eval/)은 이유를 쓰는 길을 쓴다.
"""

from collections import Counter
from collections.abc import Callable
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from agents.extractor import FOLLOW_UP_MESSAGE, condition_numbers, extract_conditions, needs_more_info
from agents.llm import LLM, LLMOutputError
from agents.needs import check_needs, extract_needs
from agents.picker import pick
from agents.recommender import recommend
from agents.self_check import customer_context, self_check
from app.decision_log import (
    STEP_EXTRACT,
    STEP_FACT,
    STEP_NEEDS,
    STEP_RECOMMEND,
    STEP_RETRIEVE,
    STEP_RISK,
    STEP_SELF_CHECK,
    STEP_SUITABILITY,
    DecisionLog,
    LogEntry,
)
from core.models import (
    Conditions,
    ConsultResult,
    Customer,
    DroppedRecommendation,
    Exclusion,
    NeedCheck,
    Product,
    Recommendation,
    RemovedSentence,
    SelfCheck,
    Status,
)
from rules.fact_check import FACT_CHECK_BASIS, FactCheckResult, extract_numbers, fact_check
from rules.suitability import SUITABILITY_BASIS, check_suitability
from search.embedder import SearchError
from search.index import Retriever
from search.shortlist import build_shortlist, match_count

DIAGNOSIS_MESSAGE = "투자성향 진단 결과가 없어 추천할 수 없어요. 먼저 투자성향 진단을 받아 주세요."
NO_SUITABLE_MESSAGE = "고객님의 투자성향에 맞는 후보 상품이 없어요."
NO_GROUNDED_MESSAGE = "근거를 확인할 수 있는 추천이 없어요. 상담원에게 문의해 주세요."
NO_PICK_MESSAGE = "조건에 맞는 상품을 고르지 못했어요. 바라는 점을 조금 다르게 말씀해 주세요."
ERROR_MESSAGE = "AI의 답을 읽지 못했어요. 다시 시도해 주세요."
SEARCH_ERROR_MESSAGE = "상품을 찾지 못했어요. 다시 시도해 주세요."
TOP_K = 10  # 검색으로 추천 단계에 넘기는 후보 수
EXCLUSION_TOP_K = 5  # 화면에 보여 주는 제외 상품 수


class FlowState(TypedDict, total=False):
    customer: Customer
    question: str
    candidates: list[Product]
    log: DecisionLog
    status: Status
    message: str | None
    given_conditions: Conditions | None   # 대화가 이미 읽은 조건. 있으면 다시 읽지 않고 되묻지도 않는다
    conditions: Conditions
    allowed: list[Product]
    shortlist: list[Product]
    exclusions: list[Exclusion]
    selected: list[Recommendation]
    picked: list[str]
    kept: list[Recommendation]
    removed_sentences: list[RemovedSentence]
    dropped: list[DroppedRecommendation]
    needs: list[str]
    self_checks: list[SelfCheck]
    need_checks: list[NeedCheck]


def _dump(items) -> list[dict]:
    return [item.model_dump() for item in items]


def _end(state: FlowState) -> str:
    return END if "status" in state else "next"


def _model_name(llm: LLM) -> dict:
    """판단 기록에 남길 모델 이름. 테스트용 가짜 LLM에는 이름이 없다."""
    name = getattr(llm, "model", None)
    return {"model": name} if name else {}


def build_graph(llm: LLM, retriever: Retriever | None = None, top_k: int = TOP_K,
                recommend_llm: LLM | None = None, judge_llm: LLM | None = None, pick_only: bool = False):
    recommend_llm = recommend_llm or llm

    def check_risk(state: FlowState) -> dict:
        risk_type = state["customer"].risk_type
        if risk_type is None:
            state["log"].add(STEP_RISK, "진단 없음", detail={"risk_type": None})
            return {"status": "진단 요청", "message": DIAGNOSIS_MESSAGE}
        state["log"].add(STEP_RISK, risk_type, detail={"risk_type": risk_type})
        return {}

    def extract(state: FlowState) -> dict:
        given = state.get("given_conditions")
        try:
            conditions = given or extract_conditions(state["question"], llm)
        except LLMOutputError:
            state["log"].add(STEP_EXTRACT, "오류")
            return {"status": "오류", "message": ERROR_MESSAGE}
        dumped = conditions.model_dump()
        count = sum(v is not None for v in dumped.values())
        state["log"].add(STEP_EXTRACT, f"조건 {count}개", detail={"conditions": dumped, **_model_name(llm)})
        if given is None and needs_more_info(conditions):
            return {"conditions": conditions, "status": "추가 질문", "message": FOLLOW_UP_MESSAGE}
        return {"conditions": conditions}

    def suitability(state: FlowState) -> dict:
        result = check_suitability(state["customer"].risk_type, state["candidates"])
        if retriever is not None:
            # 제외 상품이 수천 건일 수 있어 기록에는 건수와 등급별 집계만 남긴다
            grade_of = {p.product_id: p.risk_grade for p in state["candidates"]}
            by_grade: dict[str, int] = {}
            for e in result.exclusions:
                grade = grade_of.get(e.product_id)
                key = "없음" if grade is None else str(grade)
                by_grade[key] = by_grade.get(key, 0) + 1
            state["log"].add(
                STEP_SUITABILITY,
                f"허용 {len(result.allowed)}건, 제외 {len(result.exclusions)}건",
                basis=SUITABILITY_BASIS,
                detail={"allowed_count": len(result.allowed),
                        "excluded_count": len(result.exclusions),
                        "excluded_by_grade": by_grade},
            )
            # 허용 0건 처리는 후보 검색 단계가 한다(제외 상품을 보여 주고 끝낸다)
            return {"allowed": result.allowed, "exclusions": result.exclusions}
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

    def retrieve(state: FlowState) -> dict:
        question = state["question"]
        allowed = state["allowed"]
        shown_ids = {e.product_id for e in state["exclusions"]}
        excluded = [p for p in state["candidates"] if p.product_id in shown_ids]
        try:
            ranked = retriever.top_k(question, allowed, len(allowed))
            nearest = retriever.top_k(question, excluded, EXCLUSION_TOP_K)
        except SearchError as e:
            state["log"].add(STEP_RETRIEVE, "오류", detail={"query": question, "reason": str(e)})
            return {"status": "오류", "message": SEARCH_ERROR_MESSAGE, "exclusions": []}
        conditions = state["conditions"]
        risk_type = state["customer"].risk_type
        shortlist = build_shortlist(ranked, conditions, risk_type, top_k)
        by_id = {e.product_id: e for e in state["exclusions"]}
        shown = [by_id[p.product_id] for p in nearest]
        state["log"].add(
            STEP_RETRIEVE,
            f"후보 {len(shortlist)}건",
            detail={"query": question, "searched": len(allowed),
                    "product_type": conditions.product_type,
                    "risk_preference": conditions.risk_preference,
                    "shortlist": [p.product_id for p in shortlist],
                    "matched": [match_count(p, conditions, risk_type) for p in shortlist],
                    "shown_exclusions": [e.product_id for e in shown]},
        )
        update = {"shortlist": shortlist, "exclusions": shown}
        if not allowed:
            update.update(status="추천 없음", message=NO_SUITABLE_MESSAGE)
        return update

    def select(state: FlowState) -> dict:
        try:
            selected = recommend(state["customer"], state["question"], state["conditions"],
                                 state.get("shortlist", state["allowed"]), recommend_llm)
        except LLMOutputError:
            state["log"].add(STEP_RECOMMEND, "오류")
            return {"status": "오류", "message": ERROR_MESSAGE}
        state["log"].add(STEP_RECOMMEND, f"추천 {len(selected)}건",
                         detail={"recommended": [r.product_id for r in selected], **_model_name(recommend_llm)})
        return {"selected": selected}

    def judge(state: FlowState, products: list[Product], numbers: set[str]) -> tuple[FactCheckResult, dict]:
        """판단 모델이 추천한 상품마다 정보를 다시 읽고 이유를 판단한다."""
        log, question = state["log"], state["question"]
        needs = extract_needs(question, judge_llm)
        log.add(STEP_NEEDS, ", ".join(needs) or "없음", detail={"needs": needs, **_model_name(judge_llm)})
        by_id = {p.product_id: p for p in products}
        context = customer_context(state["customer"], question, state["conditions"])
        result = FactCheckResult(kept=[], removed_sentences=[], dropped=[])
        self_checks: list[SelfCheck] = []
        need_checks: list[NeedCheck] = []
        for rec in state["selected"]:
            product = by_id.get(rec.product_id)
            if product is None:
                result.dropped.append(DroppedRecommendation(product_id=rec.product_id, reason="후보에 없는 상품"))
                continue
            reasons, checks, answers = self_check(product, rec.reasons, context, numbers, by_id, needs, judge_llm)
            shown = Counter(check.shown for check in checks)
            log.add(STEP_SELF_CHECK, ", ".join(f"{name} {shown[name]}건" for name in ("그대로", "원문", "지움")),
                    detail={"product_id": rec.product_id, "checks": _dump(checks), "needs": _dump(answers),
                            **_model_name(judge_llm)})
            self_checks += checks
            need_checks += answers
            result.removed_sentences += [
                RemovedSentence(product_id=c.product_id, text=c.before, reason=c.why or "")
                for c in checks if c.shown == "지움"]
            if reasons:
                result.kept.append(Recommendation(product_id=rec.product_id, reasons=reasons))
            else:
                result.dropped.append(DroppedRecommendation(product_id=rec.product_id, reason="남은 근거 문장 없음"))
        return result, {"needs": needs, "self_checks": self_checks, "need_checks": need_checks}

    def verify(state: FlowState) -> dict:
        # 고객 나이("60대")도 흐름이 추천 프롬프트에 넣은 값이라 틀린 숫자가 아니다
        numbers = (condition_numbers(state["question"], state["conditions"])
                   | set(extract_numbers(state["customer"].age)))
        products = state.get("shortlist", state["allowed"])
        extra: dict = {}
        if judge_llm is None:
            result = fact_check(state["selected"], products, numbers)
        else:
            result, extra = judge(state, products, numbers)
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
                  "dropped": result.dropped, **extra}
        if result.kept:
            state["log"].approval = "대기"
            update.update(status="추천", message=None)
        else:
            update.update(status="추천 없음", message=NO_GROUNDED_MESSAGE)
        return update

    def select_by_number(state: FlowState) -> dict:
        try:
            picked = pick(state["customer"], state["question"], state.get("shortlist", state["allowed"]), recommend_llm)
        except LLMOutputError:
            state["log"].add(STEP_RECOMMEND, "오류")
            return {"status": "오류", "message": ERROR_MESSAGE}
        state["log"].add(STEP_RECOMMEND, f"추천 {len(picked)}건", detail={"recommended": picked, **_model_name(recommend_llm)})
        return {"picked": picked} if picked else {"status": "추천 없음", "message": NO_PICK_MESSAGE}

    def look_at_needs(state: FlowState) -> dict:
        """이유가 없으니 검사할 말도 없다. 고객이 꼭 원하는 것에 맞는지만 본다."""
        needs = extract_needs(state["question"], judge_llm or llm)
        state["log"].add(STEP_NEEDS, ", ".join(needs) or "없음", detail={"needs": needs, **_model_name(judge_llm or llm)})
        by_id = {p.product_id: p for p in state["allowed"]}
        checks = [c for pid in state["picked"] for c in check_needs(by_id[pid], needs, judge_llm or llm)] if needs else []
        state["log"].approval = "대기"
        return {"needs": needs, "need_checks": checks, "status": "추천", "message": None}

    graph = StateGraph(FlowState)
    graph.add_node("check_risk", check_risk)
    graph.add_node("extract", extract)
    graph.add_node("suitability", suitability)
    if retriever is not None:
        graph.add_node("retrieve", retrieve)
    graph.add_node("select", select_by_number if pick_only else select)
    graph.add_node("verify", look_at_needs if pick_only else verify)
    graph.add_edge(START, "check_risk")
    edges = [("check_risk", "extract"), ("extract", "suitability"), ("select", "verify")]
    if retriever is None:
        edges.append(("suitability", "select"))
    else:
        edges += [("suitability", "retrieve"), ("retrieve", "select")]
    for source, target in edges:
        graph.add_conditional_edges(source, _end, {"next": target, END: END})
    graph.add_edge("verify", END)
    return graph.compile()


def consult(customer: Customer, question: str, candidates: list[Product], llm: LLM,
            retriever: Retriever | None = None, top_k: int = TOP_K,
            recommend_llm: LLM | None = None, judge_llm: LLM | None = None,
            conditions: Conditions | None = None, pick_only: bool = False,
            on_step: Callable[[LogEntry], None] | None = None) -> ConsultResult:
    """llm은 조건을 읽고, recommend_llm은 상품을 고른다. 뒤의 것이 없으면 llm이 둘 다 한다.

    judge_llm을 넘기면 추천 이유를 스스로 검사하고, 없으면 인용, 숫자, 한자만 본다(뜻은 가리지 않는다).
    pick_only면 이유 없이 고른 상품 번호만 picked에 담는다.
    conditions를 넘기면 조건을 다시 읽지 않고 되묻지 않는다. on_step은 단계가 끝날 때마다 불린다.
    """
    log = DecisionLog(customer_id=customer.customer_id, question=question)
    log._on_step = on_step
    state = build_graph(llm, retriever, top_k, recommend_llm, judge_llm, pick_only).invoke(
        {"customer": customer, "question": question, "candidates": candidates, "log": log,
         "given_conditions": conditions})
    return ConsultResult(
        status=state["status"],
        customer_id=customer.customer_id,
        question=question,
        conditions=state.get("conditions"),
        exclusions=state.get("exclusions", []),
        recommendations=state.get("kept", []),
        picked=state.get("picked", []),
        removed_sentences=state.get("removed_sentences", []),
        dropped=state.get("dropped", []),
        needs=state.get("needs", []),
        self_checks=state.get("self_checks", []),
        need_checks=state.get("need_checks", []),
        message=state.get("message"),
        log=log.model_dump(),
    )
