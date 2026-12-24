"""서비스 전체를 재는 채점기: python -m eval.service shortlist|run --set dev [--name N --model M]

고르는 단계만이 아니라 실제 상담 흐름(consult)을 문항마다 돌려, 고객이 받는 추천이
적합하고, 말한 조건에 맞고, 설명에서 근거를 찾을 수 있는지 잰다.
색인과 임베딩 모델은 한 컴퓨터에, 추천 모델은 다른 컴퓨터에 있어 명령을 둘로 나눈다.
- shortlist: 색인이 있는 쪽. 저장된 조건으로 흐름의 후보 검색 단계와 같은 후보 목록을 만들어 파일에 둔다. LLM은 부르지 않는다.
- run: 추천 모델이 있는 쪽. 저장된 조건과 후보를 흐름에 넣어 그대로 돌리고 문항마다 한 줄씩 덧붙인다.
화면에는 집계만 찍는다. 질문, 상품 이름, 추천 문장은 파일에도 화면에도 남기지 않는다.
"""
import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel

from agents.flow import EXCLUSION_TOP_K, TOP_K, consult  # noqa: F401  (EXCLUSION_TOP_K: 가짜 검색기가 같은 호출을 받는다)
from agents.llm import LLM, LLMOutputError, OllamaLLM
from core.catalog import aihub_data_dir, load_aihub_securities
from core.models import Conditions, ConsultResult, Customer, Product
from eval.exam import ExamItem, exam_dir
from eval.score import (REPO, SETS, CondRow, ModelMismatch, ScoreError, _append, _file_hash, _load, _load_exam,
                        _name, read_jsonl)
from finetune.build import REQUEST_TIMEOUT, SERVER_ERRORS, _Failures, _PatientLLM
from rules.fact_check import find_quote
from rules.suitability import check_suitability, is_suitable
from search.build import open_retriever
from search.index import Retriever
from search.shortlist import build_shortlist, match_count

CODE_FILES = ("eval/service.py", "agents/flow.py", "agents/self_check.py", "agents/needs.py", "rules/fact_check.py")
_sleep = time.sleep   # 테스트에서 바꿔 끼운다
HELD = ("추가 질문", "진단 요청")   # 고객에게 되묻거나 진단을 부탁하는 상태. 추천을 시도하지 않았다


class ShortlistRow(BaseModel):
    item_id: str
    product_ids: list[str]   # 흐름의 후보 검색 단계가 보여 줄 순서
    exam: str                # 문제 파일의 해시
    index: str               # 색인의 상품 ID 목록 해시


class ServiceRow(BaseModel):
    item_id: str
    risk_type: str
    status: str
    picked: int
    suitable: bool            # 추천한 상품이 모두 투자성향에 허용된다
    stated: int               # 저장된 조건 중 상품 종류, 위험 선호를 말한 개수
    matched: bool             # 추천한 상품이 모두 말한 조건에 맞는다(말한 것이 없으면 참)
    grounded: bool            # 추천한 상품마다 이유가 있고, 이유의 인용이 모두 설명에 있다
    reasons: int
    removed_sentences: int
    dropped: int
    seconds: float
    model: str
    exam: str
    shortlist: str            # 후보 파일의 해시
    code: str
    judge: str = ""           # 스스로 검사를 맡은 모델. 비어 있으면 인용, 숫자, 한자만 보았다
    shown: dict[str, int] = {}   # 스스로 검사가 이유를 그대로 둔 수, 원문으로 바꾼 수, 지운 수


def code_fingerprint() -> str:
    digest = hashlib.sha256()
    for name in CODE_FILES:
        digest.update((REPO / name).read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()[:16]


def index_hash(retriever: Retriever) -> str:
    index = retriever.index
    return hashlib.sha256("\n".join([index.model, *index.ids]).encode("utf-8")).hexdigest()[:16]


def _customer(item: ExamItem) -> Customer:
    """eval.score와 같은 평가용 고객."""
    return Customer(customer_id="exam", label="평가", gender="언급 없음", age="언급 없음",
                    job="언급 없음", risk_type=item.risk_type)


def _check_conditions(items: list[ExamItem], conditions: dict[str, CondRow]) -> None:
    missing = sum(item.item_id not in conditions for item in items)
    if missing:
        raise ScoreError(f"저장된 조건이 없는 문항이 {missing}개 있습니다. python -m eval.score --extract-only를 먼저 돌리세요")


# ---- shortlist ----

def make_shortlists(items: list[ExamItem], conditions: dict[str, CondRow], products: list[Product],
                    retriever: Retriever, path: Path, exam: str) -> list[ShortlistRow]:
    """문항마다 흐름의 후보 검색 단계와 같은 방식으로 후보를 세워 덧붙인다. 끝난 문항은 건너뛴다."""
    _check_conditions(items, conditions)
    index = index_hash(retriever)
    known = {item.item_id for item in items}
    done: dict[str, ShortlistRow] = {}
    for row in read_jsonl(path, ShortlistRow):
        if row.item_id in done or row.item_id not in known:
            raise ScoreError(f"{path.name}에 겹치거나 문제 파일에 없는 문항이 있습니다")
        if row.exam != exam:
            raise ScoreError(f"{path.name}은 다른 문제 파일로 만든 것이라 이어 쓸 수 없습니다")
        if row.index != index:
            raise ScoreError(f"{path.name}은 다른 색인으로 만든 것이라 이어 쓸 수 없습니다. 파일을 지우고 다시 만드세요")
        done[row.item_id] = row
    for item in items:
        if item.item_id in done:
            continue
        saved = conditions[item.item_id]
        ids: list[str] = []
        if not saved.format_error:   # 조건을 못 읽은 문항은 흐름이 검색 전에 끝낸다
            allowed = check_suitability(item.risk_type, products).allowed
            ranked = retriever.top_k(item.question, allowed, len(allowed))
            ids = [p.product_id for p in build_shortlist(ranked, saved.conditions, item.risk_type, TOP_K)]
        row = ShortlistRow(item_id=item.item_id, product_ids=ids, exam=exam, index=index)
        _append(path, row)
        done[item.item_id] = row
    return [done[item.item_id] for item in items]


# ---- run ----

class _SavedConditionsLLM:
    """모델 대신 저장된 조건을 돌려준다. 읽지 못한 문항은 실제처럼 형식 오류를 낸다."""

    def __init__(self, saved: CondRow):
        self.saved = saved

    def chat_json(self, system: str, user: str, schema):
        if schema is not Conditions:
            raise AssertionError("조건 추출 말고는 이 객체로 부르지 않는다")
        if self.saved.format_error:
            raise LLMOutputError("저장된 조건이 없다")
        return self.saved.conditions


class _SavedRetriever:
    """허용된 상품에는 저장된 후보를 저장된 순서로, 제외된 상품에는 아무것도 돌려주지 않는다."""

    def __init__(self, product_ids: list[str]):
        self.product_ids = product_ids

    def top_k(self, query: str, products: list[Product], k: int) -> list[Product]:
        given = {p.product_id: p for p in products}
        return [given[pid] for pid in self.product_ids if pid in given][:k]


def consult_saved(item: ExamItem, saved: CondRow, product_ids: list[str], products: list[Product],
                  recommend_llm: LLM, judge_llm: LLM | None = None) -> ConsultResult:
    result = consult(_customer(item), item.question, products, _SavedConditionsLLM(saved),
                     retriever=_SavedRetriever(product_ids), recommend_llm=recommend_llm,  # type: ignore[arg-type]
                     judge_llm=judge_llm)
    shown = [e["detail"]["shortlist"] for e in result.log["entries"] if e["step"] == "후보 검색"
             and "shortlist" in e.get("detail", {})]
    if shown and shown[0] != product_ids:   # 상품 목록이 후보를 만들 때와 달라졌다
        raise ScoreError("저장된 후보가 흐름이 보여 준 후보와 다릅니다. 후보 파일을 다시 만드세요")
    return result


def grade(item: ExamItem, result: ConsultResult, conditions: Conditions, by_id: dict[str, Product]) -> dict:
    """결과를 판정한다. 상품 이름과 이유 문장은 담지 않는다."""
    recs = result.recommendations
    stated = (conditions.product_type is not None) + (conditions.risk_preference is not None)
    found = [by_id.get(r.product_id) for r in recs]
    suitable = all(p is not None and is_suitable(item.risk_type, p) for p in found)
    matched = all(p is not None and match_count(p, conditions, item.risk_type) == stated for p in found)
    grounded = all(p is not None and r.reasons and all(find_quote(x.quote, p.description) is not None
                                                       for x in r.reasons)
                   for r, p in zip(recs, found))
    return {"status": result.status, "picked": len(recs), "suitable": suitable, "stated": stated,
            "matched": matched, "grounded": grounded, "reasons": sum(len(r.reasons) for r in recs),
            "removed_sentences": len(result.removed_sentences), "dropped": len(result.dropped),
            "shown": dict(sorted(Counter(c.shown for c in result.self_checks).items()))}


def is_success(row: ServiceRow) -> bool:
    return row.status == "추천" and row.picked >= 1 and row.suitable and row.matched and row.grounded


def run_all(items: list[ExamItem], conditions: dict[str, CondRow], shortlists: dict[str, ShortlistRow],
            products: list[Product], recommend_llm: LLM, path: Path, exam: str, shortlist: str,
            code: str, sleep: Callable[[float], None] = time.sleep, judge_llm: LLM | None = None) -> list[ServiceRow]:
    """문항마다 상담을 돌려 파일에 덧붙인다. 끝난 문항은 건너뛴다. 서버 오류는 다시 불러 보고, 5문항 잇달아 실패하면 멈춘다."""
    _check_conditions(items, conditions)
    model = recommend_llm.model   # type: ignore[attr-defined]
    judge = judge_llm.model if judge_llm else ""   # type: ignore[attr-defined]
    done = _load(path, ServiceRow, items, model, exam)
    for row in done.values():
        if row.shortlist != shortlist:
            raise ScoreError(f"{path.name}은 다른 후보 파일로 만든 것이라 이어 쓸 수 없습니다. 다른 이름을 쓰세요")
        if row.code != code:
            raise ScoreError(f"{path.name}은 다른 코드로 만든 것이라 이어 쓸 수 없습니다. 다른 이름을 쓰세요")
        if row.judge != judge:
            raise ScoreError(f"{path.name}은 다른 판단 모델로 만든 것이라 이어 쓸 수 없습니다. 다른 이름을 쓰세요")
    missing = [item.item_id for item in items if item.item_id not in shortlists or shortlists[item.item_id].exam != exam]
    if missing:
        raise ScoreError(f"이 문제 파일의 후보가 없는 문항이 {len(missing)}개 있습니다. shortlist를 다시 돌리세요")
    by_id = {p.product_id: p for p in products}
    patient = _PatientLLM(recommend_llm, sleep)  # type: ignore[arg-type]
    patient_judge = _PatientLLM(judge_llm, sleep) if judge_llm else None  # type: ignore[arg-type]
    failures = _Failures()
    for item in items:
        if item.item_id in done:
            continue
        saved = conditions[item.item_id]
        started = time.monotonic()
        try:
            result = consult_saved(item, saved, shortlists[item.item_id].product_ids, products, patient, patient_judge)
        except SERVER_ERRORS as error:
            failures.add(RuntimeError(type(error).__name__))   # 오류 글에 질문이 섞이지 않게 종류만 남긴다
            continue
        failures.success()
        row = ServiceRow(item_id=item.item_id, risk_type=item.risk_type, seconds=round(time.monotonic() - started, 3),
                         model=model, exam=exam, shortlist=shortlist, code=code, judge=judge,
                         **grade(item, result, saved.conditions, by_id))
        _append(path, row)
        done[item.item_id] = row
    return [done[item.item_id] for item in items if item.item_id in done]


def _rate(part: int, whole: int) -> float:
    return round(part / whole, 4) if whole else 0.0


def summarize(rows: list[ServiceRow]) -> dict:
    """집계만 낸다. 문항 ID, 질문, 상품 이름은 담지 않는다."""
    n = len(rows)
    success = sum(is_success(r) for r in rows)
    held = sum(r.status in HELD for r in rows)
    stated_rows = [r for r in rows if r.stated >= 1]
    picked = sum(r.picked for r in rows)
    by_status: dict[str, int] = {}
    stated: dict[str, int] = {}
    shown: Counter[str] = Counter()
    for r in rows:
        by_status[r.status] = by_status.get(r.status, 0) + 1
        stated[str(r.stated)] = stated.get(str(r.stated), 0) + 1
        shown.update(r.shown)
    return {
        "n": n, "success": success, "success_rate": _rate(success, n),
        "held": held, "success_rate_without_held": _rate(success, n - held),
        "by_status": by_status,
        "unsuitable": sum(not r.suitable for r in rows),
        "unmatched": sum(not r.matched for r in rows if r.status == "추천"),
        "ungrounded": sum(not r.grounded for r in rows),
        "stated": dict(sorted(stated.items())),
        "with_stated": {"n": len(stated_rows), "success": sum(is_success(r) for r in stated_rows)},
        "mean_picked": round(picked / n, 4) if n else 0.0,
        "reasons_per_product": round(sum(r.reasons for r in rows) / picked, 4) if picked else 0.0,
        "removed_sentences": sum(r.removed_sentences for r in rows),
        "shown": dict(sorted(shown.items())),
        "mean_seconds": round(sum(r.seconds for r in rows) / n, 3) if n else 0.0,
        "by_risk_type": {risk: {"n": sum(r.risk_type == risk for r in rows),
                                "success": sum(is_success(r) for r in rows if r.risk_type == risk)}
                         for risk in sorted({r.risk_type for r in rows})},
    }


def _make_llm(model: str | None) -> OllamaLLM:
    from ollama import Client
    return OllamaLLM(model=model, client=Client(timeout=REQUEST_TIMEOUT))


def _saved_conditions(path: Path, items: list[ExamItem], exam: str) -> dict[str, CondRow]:
    known = {item.item_id for item in items}
    found: dict[str, CondRow] = {}
    for row in read_jsonl(path, CondRow):
        if row.item_id not in known or row.exam != exam:
            raise ScoreError(f"{path.name}이 이 문제 파일의 것이 아닙니다")
        found[row.item_id] = row
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m eval.service")
    sub = parser.add_subparsers(dest="command", required=True)
    short = sub.add_parser("shortlist", help="저장된 조건으로 문항별 후보 목록을 만든다(색인이 있는 컴퓨터)")
    short.add_argument("--set", dest="exam_set", choices=SETS, required=True)
    run = sub.add_parser("run", help="후보 목록으로 실제 상담 흐름을 돌려 잰다(추천 모델이 있는 컴퓨터)")
    run.add_argument("--set", dest="exam_set", choices=SETS, required=True)
    run.add_argument("--name", type=_name, required=True, help="점수 파일 이름표")
    run.add_argument("--model", default=None, help="상품을 고를 모델")
    run.add_argument("--judge-model", default=None, help="추천 이유를 스스로 검사할 모델. 없으면 인용, 숫자, 한자만 본다")
    args = parser.parse_args(argv)

    try:
        out = exam_dir()
        exam_path = out / f"{args.exam_set}.jsonl"
        items = _load_exam(exam_path)
        exam = _file_hash(exam_path)
        conditions = _saved_conditions(out / f"{args.exam_set}.conditions.jsonl", items, exam)
        shortlist_path = out / f"{args.exam_set}.shortlist.jsonl"
        if args.command == "shortlist":
            products, retriever = open_retriever()
            rows = make_shortlists(items, conditions, products, retriever, shortlist_path, exam)
            print(json.dumps({"set": args.exam_set, "n": len(rows), "empty": sum(not r.product_ids for r in rows),
                              "exam": exam, "index": index_hash(retriever),
                              "shortlist": _file_hash(shortlist_path)}, ensure_ascii=False))
            return 0
        if not shortlist_path.exists():
            raise ScoreError("후보 파일이 없습니다. 색인이 있는 컴퓨터에서 shortlist를 먼저 돌리세요")
        shortlists = {r.item_id: r for r in read_jsonl(shortlist_path, ShortlistRow)}
        shortlist = _file_hash(shortlist_path)
        code = code_fingerprint()
        llm = _make_llm(args.model)
        products = load_aihub_securities(aihub_data_dir())
        rows = run_all(items, conditions, shortlists, products, llm,
                       out / f"{args.exam_set}.service.{args.name}.jsonl", exam, shortlist, code, _sleep,
                       _make_llm(args.judge_model) if args.judge_model else None)
        if len(rows) < len(items):   # 일부만 낸 집계는 성공률을 부풀리므로 찍지 않는다
            raise ScoreError(f"서버 오류로 {len(items) - len(rows)}개 문항을 못 돌렸습니다. 같은 명령으로 이어 돌리세요")
    except ModelMismatch as error:
        print(error, file=sys.stderr)
        return 2
    except (ScoreError, RuntimeError, FileNotFoundError) as error:
        print(error, file=sys.stderr)
        return 1
    print(json.dumps({"set": args.exam_set, "name": args.name, "model": llm.model, "exam": exam,
                      "shortlist": shortlist, "code": code, **summarize(rows)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
