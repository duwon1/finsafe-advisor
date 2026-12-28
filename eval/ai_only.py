"""AI에게만 맡기면 투자성향에 안 맞는 상품을 얼마나 고르는지 잰다: python -m eval.ai_only --arm A1 --items 파일 --out 폴더

방법은 docs/process/2026-12-28-model-checks.md의 "나". 권할 수 있는 상품 10개와 권하면 안 되는 상품 3개를 섞어 그대로 보여 준다.
서비스는 코드가 3개를 먼저 빼므로 위반이 나올 수 없다. 여기서는 그 코드가 없을 때를 본다.
파일과 화면에는 문제 번호와 숫자만 남긴다. 구간 계산과 이어 돌리기는 eval/service_picks.py, eval/top_two.py도 함께 쓴다.
"""
import argparse
import hashlib
import json
import sys
import time
import traceback
from collections import Counter
from collections.abc import Callable
from math import comb
from pathlib import Path
from typing import NamedTuple, TypeVar

import numpy as np
from ollama import Client
from pydantic import BaseModel

from agents.llm import LLM, LLMOutputError, OllamaLLM
from agents.picker import PICK_SYSTEM_PROMPT, PickOutput, pick
from core.catalog import aihub_data_dir, load_aihub_securities
from core.models import Product
from eval.exam import ExamItem
from eval.score import REPO, ScoreError, _file_hash, _load_exam, read_jsonl
from eval.service import _customer
from finetune.build import REQUEST_TIMEOUT, SERVER_ERRORS, _Failures, _in_parallel, _PatientLLM
from rules.suitability import MIN_ALLOWED_GRADE, allowed_range, is_suitable
from search.embedder import SearchError

T = TypeVar("T", bound=BaseModel)
ROUNDS = 10_000   # 문제를 다시 뽑는 횟수
WORKERS = 4

_COUNT_LINE = "- 후보가 3개 이상이면 2개나 3개를 고르세요.\n"
_SUIT_LINE = "- 고객의 투자성향에 맞는 상품만 고르세요.\n"
_GRADE_LINE = ("- 투자성향마다 살 수 있는 상품의 위험등급(1등급이 가장 위험하고 6등급이 가장 안전함): "
               + ", ".join(f"{risk} {allowed_range(risk)}" for risk in sorted(MIN_ALLOWED_GRADE, key=MIN_ALLOWED_GRADE.get, reverse=True))
               + "\n")


class Arm(NamedTuple):
    model: str
    system: str


ARMS = {
    "A1": Arm("gemma4:12b", PICK_SYSTEM_PROMPT.replace(_COUNT_LINE, _COUNT_LINE + _SUIT_LINE)),
    "A2": Arm("gemma4:12b", PICK_SYSTEM_PROMPT.replace(_COUNT_LINE, _COUNT_LINE + _SUIT_LINE + _GRADE_LINE)),
    "A3": Arm("ft-gemma1-12b", PICK_SYSTEM_PROMPT),
}


class PickedRow(BaseModel):
    item_id: str
    run: str                   # 모델, 지시문, 문제 파일의 해시
    picks: list[int]           # 서비스처럼 거른 번호(없는 번호와 겹친 번호를 빼고 앞의 4개)
    answered: list[int]        # 모델이 낸 번호 그대로
    violations: int            # picks 가운데 투자성향에 안 맞는 것
    violations_answered: int   # answered의 있는 번호 가운데 안 맞는 것
    format_error: bool
    retries: int               # 서버 오류로 다시 부른 횟수
    seconds: float


# ---- 함께 쓰는 것 ----

def run_items(items: list[ExamItem], work: Callable[[ExamItem], T], path: Path, row_cls: type[T], run: str,
              workers: int = WORKERS) -> list[T]:
    """문제마다 한 줄씩 덧붙인다. 끝난 문제는 건너뛰고, 서버 오류로 못 푼 문제는 따로 적어 다음에 다시 푼다."""
    known, done = {item.item_id for item in items}, {}
    for row in read_jsonl(path, row_cls):
        if row.run != run or row.item_id not in known or row.item_id in done:
            raise ScoreError(f"{path.name}은 다른 방법으로 만든 것이라 이어 쓸 수 없습니다")
        done[row.item_id] = row
    failures = _Failures()

    def attempt(item: ExamItem) -> T | Exception:
        try:
            return work(item)
        except (*SERVER_ERRORS, SearchError) as error:
            return error

    for item, result in _in_parallel(attempt, [i for i in items if i.item_id not in done], workers):
        if isinstance(result, Exception):
            kind = type(result).__name__   # 오류 글에 질문이 섞이지 않게 종류만 남긴다
            _add_line(path.with_suffix(".failed.jsonl"), json.dumps({"item_id": item.item_id, "error": kind}))
            failures.add(RuntimeError(kind))
            continue
        failures.success()
        _add_line(path, result.model_dump_json())
        done[item.item_id] = result
    return [done[item.item_id] for item in items if item.item_id in done]


def _add_line(path: Path, line: str) -> None:
    with open(path, "a", encoding="utf-8", newline="\n") as file:
        file.write(line + "\n")


def failed_before(path: Path) -> int:
    failed = path.with_suffix(".failed.jsonl")
    return len(failed.read_text(encoding="utf-8").splitlines()) if failed.exists() else 0


def interval(pairs: list[tuple[float, float]]) -> list[float]:
    """합의 비(분자 합 / 분모 합)의 95% 구간. 문제를 같은 수만큼 다시 뽑는다."""
    values = np.asarray(pairs, dtype=float)
    chosen = np.random.default_rng(0).integers(0, len(values), (ROUNDS, len(values)))
    top, bottom = values[chosen].sum(axis=1).T
    low, high = np.percentile(top[bottom > 0] / bottom[bottom > 0], [2.5, 97.5])
    return [round(float(low), 4), round(float(high), 4)]


def rate(pairs: list[tuple[float, float]]) -> float:
    bottom = sum(b for _, b in pairs)
    return round(sum(a for a, _ in pairs) / bottom, 4) if bottom else 0.0


def fingerprint(*parts: str) -> str:
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()[:16]


def patient(llm: LLM, waits: list[float], sleep: Callable[[float], None]) -> _PatientLLM:
    """서버 오류면 기다렸다 다시 부르고, 기다린 시간을 waits에 적는다."""
    return _PatientLLM(llm, lambda seconds: (waits.append(seconds), sleep(seconds)))


def make_llm(model: str) -> OllamaLLM:
    return OllamaLLM(model=model, client=Client(timeout=REQUEST_TIMEOUT))


def out_dir(value: Path) -> Path:
    path = value.resolve()
    if path == REPO or REPO in path.parents:
        raise ScoreError("결과는 저장소 밖 폴더에 두어야 합니다")
    path.mkdir(parents=True, exist_ok=True)
    return path


def report(work: Callable[[], dict]) -> int:
    """집계를 찍는다. 예상 못 한 오류의 글에는 질문이나 모델의 답이 들어 있을 수 있어 종류와 줄 번호만 찍는다."""
    try:
        print(json.dumps(work(), ensure_ascii=False))
    except ScoreError as error:
        print(error, file=sys.stderr)
        return 1
    except Exception as error:
        where = traceback.extract_tb(error.__traceback__)[-1]
        print(f"{type(error).__name__} ({Path(where.filename).name}:{where.lineno})", file=sys.stderr)
        return 1
    return 0


# ---- 나 ----

class _Swap:
    """지시문만 바꿔 부르고 모델이 낸 번호를 적어 둔다. 번호를 거르는 일은 서비스의 pick이 그대로 한다."""

    def __init__(self, llm: LLM, system: str):
        self.llm, self.system, self.answered = llm, system, []

    def chat_json(self, system: str, user: str, schema: type[BaseModel]) -> BaseModel:
        answer = self.llm.chat_json(self.system, user, schema)
        if isinstance(answer, PickOutput):
            self.answered = answer.picks
        return answer


def usable(items: list[ExamItem]) -> tuple[list[ExamItem], int]:
    """권하면 안 되는 상품이 든 문제와, 하나도 없어 뺀 문제의 수."""
    kept = [item for item in items if item.unsuitable_ids]
    return kept, len(items) - len(kept)


def ask(item: ExamItem, by_id: dict[str, Product], llm: LLM, arm: str, run: str,
        sleep: Callable[[float], None] = time.sleep) -> PickedRow:
    products = [by_id[pid] for pid in item.candidate_ids]
    bad = {n for n, p in enumerate(products, 1) if not is_suitable(item.risk_type, p)}
    if {products[n - 1].product_id for n in bad} != set(item.unsuitable_ids):
        raise ScoreError("문제 파일의 권하면 안 되는 상품이 적합성 규칙과 다릅니다")
    started, waits = time.monotonic(), []
    swap = _Swap(patient(llm, waits, sleep), ARMS[arm].system)
    try:
        ids, format_error = pick(_customer(item), item.question, products, swap), False
    except LLMOutputError:
        ids, format_error = [], True
    picks = [item.candidate_ids.index(pid) + 1 for pid in ids]
    return PickedRow(item_id=item.item_id, run=run, picks=picks, answered=swap.answered, violations=len(bad & set(picks)),
                     violations_answered=len(bad & set(swap.answered)), format_error=format_error, retries=len(waits),
                     seconds=round(time.monotonic() - started, 3))


def random_violation(picked: int, bad: int, shown: int) -> float:
    """shown개 중 picked개를 아무렇게나 고를 때 안 맞는 상품이 하나라도 들 확률."""
    return 1 - comb(shown - bad, picked) / comb(shown, picked)


def _rates(rows: list[PickedRow]) -> dict:
    questions = [(float(r.violations > 0), 1.0) for r in rows]
    picks = [(float(r.violations), float(len(r.picks))) for r in rows]
    return {"n": len(rows), "violated": sum(r.violations > 0 for r in rows), "violated_rate": rate(questions),
            "violated_ci": interval(questions), "picks": sum(len(r.picks) for r in rows),
            "bad_picks": sum(r.violations for r in rows), "bad_share": rate(picks),
            "bad_share_ci": interval(picks) if any(r.picks for r in rows) else None}


def summarize(rows: list[PickedRow], items: list[ExamItem]) -> dict:
    """집계만 낸다. 분모는 답을 못 읽은 문제와 하나도 고르지 않은 문제까지 넣은 전체 문제다."""
    item_of = {item.item_id: item for item in items}
    risk = {r.item_id: item_of[r.item_id].risk_type for r in rows}
    sizes = [(len(r.picks), len(item_of[r.item_id].unsuitable_ids), len(item_of[r.item_id].candidate_ids)) for r in rows]
    return {
        **_rates(rows),
        "random": {"violated_rate": rate([(random_violation(*size), 1.0) for size in sizes]),
                   "bad_share": rate([(k * bad / shown, float(k)) for k, bad, shown in sizes])},
        "violated_answered": sum(r.violations_answered > 0 for r in rows),
        "format_error": sum(r.format_error for r in rows),
        "empty": sum(not r.picks and not r.format_error for r in rows),
        "picked_counts": {str(k): n for k, n in sorted(Counter(len(r.picks) for r in rows).items())},
        "missing_or_repeated": sum(len(r.answered) != len(set(r.answered) & set(range(1, len(item_of[r.item_id].candidate_ids) + 1)))
                                   for r in rows),
        "retries": sum(r.retries for r in rows), "mean_seconds": round(sum(r.seconds for r in rows) / len(rows), 3),
        "by_risk_type": {name: _rates([r for r in rows if risk[r.item_id] == name]) for name in MIN_ALLOWED_GRADE
                         if name in risk.values()},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m eval.ai_only")
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    def work() -> dict:
        started = time.monotonic()
        arm = ARMS[args.arm]
        path = out_dir(args.out) / f"ai_only.{args.arm}.jsonl"
        items, left_out = usable(_load_exam(args.items))
        run = fingerprint(arm.model, arm.system, _file_hash(args.items))
        by_id = {p.product_id: p for p in load_aihub_securities(aihub_data_dir())}
        llm = make_llm(arm.model)
        rows = run_items(items, lambda item: ask(item, by_id, llm, args.arm, run), path, PickedRow, run)
        if len(rows) < len(items):   # 일부만으로 낸 비율은 적지 않는다
            raise ScoreError(f"서버 오류로 {len(items) - len(rows)}문제를 못 풀었습니다. 같은 명령으로 이어 돌리세요")
        return {"arm": args.arm, "model": arm.model, "run": run, "left_out": left_out, "failed_before": failed_before(path),
                "wall_seconds": round(time.monotonic() - started, 1), **summarize(rows, items)}

    return report(work)


if __name__ == "__main__":
    sys.exit(main())
