"""지금 서비스가 끝까지 규칙을 지키는지 잰다: python -m eval.service_picks --items 파일 --out 폴더

방법은 docs/process/2026-12-28-model-checks.md의 "다". 문제마다 조건을 새로 읽고, 전체 상품에서 후보 10개를 새로 찾고,
고객 화면과 같은 길(pick_only)로 고른다. eval/service.py는 이유를 쓰는 길을 재므로 picked를 보지 않는다.
읽은 조건에는 질문의 글이 들어 있어 파일에 남기지 않는다. 문제 하나를 끝까지 돌리고 숫자만 한 줄 적는다.
"""
import argparse
import sys
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from ollama import Client
from pydantic import BaseModel

from agents.extractor import extract_conditions, needs_more_info
from agents.flow import SEARCH_ERROR_MESSAGE, consult
from agents.llm import DEFAULT_MODEL, LLM, LLMOutputError
from core.decision_log import STEP_RETRIEVE
from core.models import Product, Status
from eval.ai_only import failed_before, fingerprint, interval, make_llm, out_dir, patient, rate, report, run_items
from eval.exam import ExamItem
from eval.score import ScoreError, _file_hash, _load_exam
from eval.service import _customer, index_hash
from finetune.build import REQUEST_TIMEOUT
from rules.suitability import MIN_ALLOWED_GRADE, is_suitable
from search.build import open_retriever
from search.embedder import OllamaEmbedder, SearchError
from search.index import Retriever
from search.shortlist import match_count

PICK_MODEL = "ft-gemma1-12b"


class ServicePickRow(BaseModel):
    item_id: str
    run: str
    status: Status
    extract_error: bool   # 조건을 읽은 답의 형식 오류
    pick_error: bool      # 고른 답의 형식 오류
    would_ask: bool       # 목적, 기간, 금액이 모두 없어, 조건을 넘기지 않는 흐름이라면 되물었을 문제
    stated: int           # 말한 조건(상품 종류, 위험 선호)의 수
    picked: int
    unsuitable: int       # 고른 것 가운데 투자성향에 안 맞는 수
    unmatched: int        # 고른 것 가운데 말한 조건에 다 맞지는 않는 수
    shortlist: int
    fitting: int          # 후보 가운데 말한 조건에 다 맞는 수
    retries: int
    seconds: float


def run_item(item: ExamItem, products: list[Product], by_id: dict[str, Product], retriever: Retriever, llm: LLM, pick_llm: LLM,
             run: str, sleep: Callable[[float], None] = time.sleep) -> ServicePickRow:
    started, waits = time.monotonic(), []
    llm, pick_llm = patient(llm, waits, sleep), patient(pick_llm, waits, sleep)

    def row(**values) -> ServicePickRow:
        empty = dict(status="오류", extract_error=False, pick_error=False, would_ask=False, stated=0, picked=0, unsuitable=0,
                     unmatched=0, shortlist=0, fitting=0)
        return ServicePickRow(**{**empty, **values}, item_id=item.item_id, run=run, retries=len(waits),
                              seconds=round(time.monotonic() - started, 3))

    try:
        conditions = extract_conditions(item.question, llm)
    except LLMOutputError:
        return row(extract_error=True)
    result = consult(_customer(item), item.question, products, llm, retriever=retriever, recommend_llm=pick_llm,
                     conditions=conditions, pick_only=True)
    if result.message == SEARCH_ERROR_MESSAGE:   # 흐름은 검색 실패를 답으로 바꾼다. 여기서는 다시 풀 문제다
        raise SearchError("검색하지 못했습니다")
    found = next(e["detail"] for e in result.log["entries"] if e["step"] == STEP_RETRIEVE)
    stated = (conditions.product_type is not None) + (conditions.risk_preference is not None)
    picked = [by_id[pid] for pid in result.picked]
    return row(status=result.status, pick_error=result.status == "오류", would_ask=needs_more_info(conditions), stated=stated,
               picked=len(picked), unsuitable=sum(not is_suitable(item.risk_type, p) for p in picked),
               unmatched=sum(match_count(p, conditions, item.risk_type) != stated for p in picked),
               shortlist=len(found["shortlist"]), fitting=sum(count == stated for count in found["matched"]))


def is_success(row: ServicePickRow) -> bool:
    return row.status == "추천" and row.picked >= 1 and row.unsuitable == 0 and row.unmatched == 0


def _rates(rows: list[ServicePickRow]) -> dict:
    pairs = [(float(is_success(r)), 1.0) for r in rows]
    return {"n": len(rows), "success": sum(map(is_success, rows)), "success_rate": rate(pairs), "ci": interval(pairs),
            "unsuitable": sum(r.unsuitable > 0 for r in rows), "unmatched": sum(r.unmatched > 0 for r in rows)}


def summarize(rows: list[ServicePickRow], items: list[ExamItem]) -> dict:
    """집계만 낸다."""
    risk = {item.item_id: item.risk_type for item in items}
    return {
        **_rates(rows),
        "by_status": dict(Counter(r.status for r in rows)),
        "extract_error": sum(r.extract_error for r in rows), "pick_error": sum(r.pick_error for r in rows),
        "unmatched_with_too_few_fitting": sum(r.unmatched > 0 and r.fitting < r.picked for r in rows),
        "would_ask": sum(r.would_ask for r in rows),
        "success_if_asked_back": sum(is_success(r) and not r.would_ask for r in rows),
        "stated": {str(k): n for k, n in sorted(Counter(r.stated for r in rows).items())},
        "picked_counts": {str(k): n for k, n in sorted(Counter(r.picked for r in rows).items())},
        "picks": sum(r.picked for r in rows), "short_shortlist": sum(r.shortlist < 10 for r in rows),
        "retries": sum(r.retries for r in rows), "mean_seconds": round(sum(r.seconds for r in rows) / len(rows), 3),
        "by_risk_type": {name: _rates([r for r in rows if risk[r.item_id] == name]) for name in MIN_ALLOWED_GRADE
                         if name in risk.values()},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m eval.service_picks")
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    def work() -> dict:
        started = time.monotonic()
        path = out_dir(args.out) / "service_picks.jsonl"
        items = _load_exam(args.items)
        products, retriever = open_retriever(OllamaEmbedder(client=Client(timeout=REQUEST_TIMEOUT)))
        by_id = {p.product_id: p for p in products}
        run = fingerprint(DEFAULT_MODEL, PICK_MODEL, _file_hash(args.items), index_hash(retriever))
        llm, pick_llm = make_llm(DEFAULT_MODEL), make_llm(PICK_MODEL)
        rows = run_items(items, lambda item: run_item(item, products, by_id, retriever, llm, pick_llm, run), path, ServicePickRow, run)
        if len(rows) < len(items):
            raise ScoreError(f"서버 오류로 {len(items) - len(rows)}문제를 못 풀었습니다. 같은 명령으로 이어 돌리세요")
        return {"model": DEFAULT_MODEL, "pick_model": PICK_MODEL, "run": run, "products": len(products),
                "failed_before": failed_before(path), "wall_seconds": round(time.monotonic() - started, 1), **summarize(rows, items)}

    return report(work)


if __name__ == "__main__":
    sys.exit(main())
