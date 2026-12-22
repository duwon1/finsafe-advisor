"""고르는 단계와 사실 검증 뒤 점수를 나눠 재는 채점기: python -m eval.score --set dev --name before [--model M]

고정 문제 파일의 문항마다 실제 상담과 같은 recommend()와 fact_check()를 돌려 집계만 한 줄로 찍는다(설계 4장).
조건 추출은 언제나 기본 모델로 한 번만 뽑아 파일에 두어, 전후 비교가 같은 입력을 받게 한다.
1시간 넘게 도는 일이라 문항마다 파일에 덧붙이고, 다시 돌리면 끝난 문항은 건너뛴다.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from agents.extractor import condition_numbers, extract_conditions, needs_more_info
from agents.llm import LLM, NUM_CTX, LLMOutputError, OllamaLLM
from agents.recommender import recommend
from core.catalog import aihub_data_dir, load_aihub_securities
from core.models import Conditions, Customer, Product, Recommendation
from eval.exam import ExamItem, exam_dir, f1, load_items, random_f1
from rules.fact_check import fact_check
from rules.suitability import check_suitability

SETS = ("dev", "tune", "train")
T = TypeVar("T", bound=BaseModel)
REPO = Path(__file__).resolve().parent.parent
# 점수를 바꿀 수 있는 코드. 순서가 바뀌면 지문도 바뀐다.
CODE_FILES = ("agents/llm.py", "agents/recommender.py", "agents/extractor.py", "core/models.py",
              "rules/fact_check.py", "rules/suitability.py", "eval/exam.py", "eval/score.py")


class ScoreError(ValueError):
    """채점 파일이 맞지 않는다. 메시지에 문항 내용은 담지 않는다."""


class ModelMismatch(ScoreError):
    """다른 모델로 돌린 점수 위에 이어 쓰려 했다."""


class Row(BaseModel):
    item_id: str
    risk_type: str
    picked: int
    gold: int
    f1_select: float
    f1_final: float
    f1_random: float
    no_recommendation: bool
    format_error: bool
    hit_limit: bool
    no_conditions: bool
    unseen_gold: bool
    seconds: float
    model: str = ""   # 고르기에 쓴 모델. 이름표 하나에 모델이 섞이지 않게 한다
    exam: str = ""    # 채점한 문제 파일의 해시 앞 16자리
    code: str = ""    # 채점한 코드의 지문
    selected: list[Recommendation] = []   # recommend()가 돌려준 그대로. LLM 없이 최종 점수를 다시 낼 때 쓴다


class CondRow(BaseModel):
    item_id: str
    model: str
    format_error: bool
    conditions: Conditions
    exam: str = ""


def code_fingerprint() -> str:
    """CODE_FILES 내용의 해시 앞 16자리. 줄바꿈 방식(CRLF, LF)은 구분하지 않는다."""
    digest = hashlib.sha256()
    for name in CODE_FILES:
        digest.update((REPO / name).read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()[:16]


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def read_jsonl(path: Path, model_cls: type[T]) -> list[T]:
    """한 줄에 하나씩 읽는다. 쓰다 끊긴 마지막 줄은 버리고 파일을 고쳐 쓴다. 다른 줄이 깨졌으면 오류.

    바이트로 읽고 \\n으로만 자른다. 글자 중간에서 끊긴 줄도 있고, 값 안의 U+2028이 줄바꿈으로 갈리면 안 된다.
    """
    if not path.exists():
        return []
    data = path.read_bytes()
    lines = [line.rstrip(b"\r") for line in data.split(b"\n") if line.strip()]
    records: list[T] = []
    broken_tail = False
    for number, line in enumerate(lines, 1):
        try:
            records.append(model_cls.model_validate_json(line))
        except ValidationError:
            if number != len(lines):
                raise ScoreError(f"{path.name}의 {number}번째 줄을 읽을 수 없습니다") from None
            broken_tail = True   # 마지막 줄만 깨졌으면 쓰다 끊긴 것이다
    if broken_tail or (data and not data.endswith(b"\n")):
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(b"".join(line + b"\n" for line in lines[:len(records)]))
        os.replace(tmp, path)
    return records


def _append(path: Path, record: BaseModel) -> None:
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(record.model_dump_json() + "\n")
        f.flush()
        os.fsync(f.fileno())


def _load(path: Path, model_cls: type[T], items: list[ExamItem], model: str, exam: str,
          code: str = "") -> dict[str, T]:
    """저장된 줄을 문항 ID로 모은다. 겹치거나 문제 파일에 없는 줄, 다른 모델이나 다른 문제 파일의 줄은 오류.

    점수(Row)는 다른 코드로 만든 줄도 오류다. 조건(CondRow)은 코드가 바뀌어도 일부러 다시 쓴다.
    """
    known = {item.item_id for item in items}
    found: dict[str, T] = {}
    for record in read_jsonl(path, model_cls):
        if record.item_id in found:
            raise ScoreError(f"{path.name}에 겹치는 문항이 있습니다")
        if record.item_id not in known:
            raise ScoreError(f"{path.name}에 문제 파일에 없는 문항이 있습니다")
        if record.exam != exam:
            raise ScoreError(f"{path.name}은 다른 문제 파일로 만든 것이라 이어 쓸 수 없습니다")
        if record.model != model:
            if model_cls is CondRow:
                raise ModelMismatch(f"{path.name}의 조건은 {record.model or '알 수 없는'} 모델로 뽑은 것입니다. "
                                    f"지금 기본 모델은 {model}이니 OLLAMA_MODEL을 확인하세요")
            raise ModelMismatch(f"{path.name}은 {record.model or '알 수 없는'} 모델로 만든 점수입니다. "
                                f"{model} 모델로 이어 쓸 수 없으니 다른 이름을 쓰세요")
        if isinstance(record, Row) and record.code != code:
            raise ScoreError(f"{path.name}은 다른 코드로 만든 점수라 이어 쓸 수 없습니다. 다른 이름을 쓰세요")
        found[record.item_id] = record
    return found


def extract_all(items: list[ExamItem], llm: LLM, path: Path, model: str,
                exam: str = "") -> tuple[dict[str, Conditions], int]:
    """문항마다 조건을 한 번만 뽑아 파일에 덧붙인다. 형식 오류는 빈 조건으로 두고 개수를 센다."""
    saved = _load(path, CondRow, items, model, exam)
    for item in items:
        if item.item_id in saved:
            continue
        try:
            row = CondRow(item_id=item.item_id, model=model, exam=exam, format_error=False,
                          conditions=extract_conditions(item.question, llm))
        except LLMOutputError:
            row = CondRow(item_id=item.item_id, model=model, exam=exam, format_error=True,
                          conditions=Conditions())
        _append(path, row)
        saved[item.item_id] = row
    return ({item_id: row.conditions for item_id, row in saved.items()},
            sum(row.format_error for row in saved.values()))


def score_item(item: ExamItem, conditions: Conditions, by_id: dict[str, Product], llm: LLM,
               train_golds: set[str]) -> Row:
    started = time.monotonic()
    customer = Customer(customer_id="exam", label="평가", gender="언급 없음", age="언급 없음",
                        job="언급 없음", risk_type=item.risk_type)
    missing = sum(pid not in by_id for pid in item.candidate_ids)
    if missing:
        raise ScoreError(f"문항의 후보 {missing}개가 상품 목록에 없습니다")
    allowed = check_suitability(item.risk_type, [by_id[pid] for pid in item.candidate_ids]).allowed
    gold = set(item.gold_ids)
    selected = []
    format_error = False
    try:
        selected = recommend(customer, item.question, conditions, allowed, llm)
    except LLMOutputError:
        format_error = True
    picked = {r.product_id for r in selected}
    kept: set[str] = set()
    if selected:
        numbers = condition_numbers(item.question, conditions)   # 나이는 "언급 없음"이라 더할 숫자가 없다
        kept = {r.product_id for r in fact_check(selected, allowed, numbers).kept}
    last_tokens = getattr(llm, "last_tokens", None)
    return Row(
        item_id=item.item_id, risk_type=item.risk_type, picked=len(picked), gold=len(gold),
        f1_select=f1(picked, gold), f1_final=f1(kept, gold),
        f1_random=random_f1(max(1, len(picked)), len(gold), len(allowed)) if allowed else 0.0,
        no_recommendation=bool(picked) and not kept, format_error=format_error,
        hit_limit=last_tokens is not None and last_tokens >= NUM_CTX,
        no_conditions=(conditions.purpose is None and conditions.period_months is None
                       and conditions.amount_won is None),
        unseen_gold=not (gold & train_golds), seconds=round(time.monotonic() - started, 3),
        selected=selected)


def score_all(items: list[ExamItem], conditions: dict[str, Conditions], by_id: dict[str, Product],
              llm: LLM, train_golds: set[str], path: Path, model: str, exam: str = "",
              code: str = "") -> list[Row]:
    """문항마다 채점해 파일에 덧붙인다. 끝난 문항은 건너뛴다. 다른 오류는 그대로 올려 보낸다."""
    done = _load(path, Row, items, model, exam, code)
    for item in items:
        if item.item_id in done:
            continue
        row = score_item(item, conditions[item.item_id], by_id, llm, train_golds).model_copy(
            update={"model": model, "exam": exam, "code": code})
        _append(path, row)
        done[item.item_id] = row
    return [done[item.item_id] for item in items]


def _means(rows: list[Row]) -> dict:
    n = len(rows)

    def mean(values) -> float:
        return round(sum(values) / n, 4) if n else 0.0

    return {"n": n, "f1_select": mean(r.f1_select for r in rows),
            "f1_final": mean(r.f1_final for r in rows), "f1_random": mean(r.f1_random for r in rows)}


def summarize(rows: list[Row]) -> dict:
    """집계만 낸다. 문항 ID, 질문, 상품 이름은 담지 않는다."""
    flags = ("no_recommendation", "format_error", "hit_limit", "no_conditions", "unseen_gold")
    return {
        **_means(rows),
        "by_risk_type": {risk: _means([r for r in rows if r.risk_type == risk])
                         for risk in sorted({r.risk_type for r in rows})},
        "unseen_gold": _means([r for r in rows if r.unseen_gold]),
        "counts": {**{flag: sum(getattr(r, flag) for r in rows) for flag in flags},
                   "empty_selection": sum(r.picked == 0 and not r.format_error for r in rows)},
        "mean_seconds": round(sum(r.seconds for r in rows) / len(rows), 3) if rows else 0.0,
    }


def count_nulls(conditions: list[Conditions]) -> dict[str, int]:
    """칸마다 비어 있는 문항 수와, 목적·기간·금액이 모두 빈 문항 수."""
    fields = ("purpose", "period_months", "amount_won", "product_type", "risk_preference")
    return {**{field: sum(getattr(c, field) is None for c in conditions) for field in fields},
            "all_three_null": sum(needs_more_info(c) for c in conditions)}


def _load_exam(path: Path) -> list[ExamItem]:
    try:
        return load_items(path)
    except ValidationError:   # 오류 글에 질문이 들어 있으므로 파일 이름만 알린다
        raise ScoreError(f"{path.name}을 읽을 수 없습니다") from None


def _name(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", value):
        raise argparse.ArgumentTypeError("이름표는 영문, 숫자, _, -만 쓸 수 있습니다")
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m eval.score")
    parser.add_argument("--set", dest="exam_set", choices=SETS, required=True)
    parser.add_argument("--name", type=_name, help="점수 파일 이름표(전, 후 등). 채점할 때는 꼭 필요하다")
    parser.add_argument("--model", default=None, help="고르기에 쓸 모델(조건 추출은 언제나 기본 모델)")
    parser.add_argument("--extract-only", action="store_true", help="조건만 뽑아 파일에 두고 채점하지 않는다")
    args = parser.parse_args(argv)
    if args.name is None and not args.extract_only:
        parser.error("채점하려면 --name이 필요합니다")

    try:
        out = exam_dir()
        exam_path = out / f"{args.exam_set}.jsonl"
        items = _load_exam(exam_path)
        exam = _file_hash(exam_path)
        conditions_path = out / f"{args.exam_set}.conditions.jsonl"
        extract_llm = OllamaLLM()
        if args.extract_only:
            conditions, extract_errors = extract_all(items, extract_llm, conditions_path, extract_llm.model, exam)
            print(json.dumps({"set": args.exam_set, "extract_model": extract_llm.model,
                              "extract_format_errors": extract_errors, "n": len(items), "exam": exam,
                              "conditions": _file_hash(conditions_path),
                              "null_counts": count_nulls(list(conditions.values()))}, ensure_ascii=False))
            return 0
        code = code_fingerprint()
        train_golds = {pid for item in _load_exam(out / "train.jsonl") for pid in item.gold_ids}
        select_llm = OllamaLLM(model=args.model)
        rows_path = out / f"{args.exam_set}.{args.name}.rows.jsonl"
        _load(rows_path, Row, items, select_llm.model, exam, code)   # LLM을 부르기 전에 섞임을 막는다
        by_id = {p.product_id: p for p in load_aihub_securities(aihub_data_dir())}
        conditions, extract_errors = extract_all(items, extract_llm, conditions_path, extract_llm.model, exam)
        conditions_hash = _file_hash(conditions_path)
        rows = score_all(items, conditions, by_id, select_llm, train_golds, rows_path, select_llm.model, exam, code)
    except ModelMismatch as error:
        print(error, file=sys.stderr)
        return 2
    except (ScoreError, RuntimeError, FileNotFoundError) as error:
        print(error, file=sys.stderr)
        return 1
    result = {"set": args.exam_set, "name": args.name, "model": select_llm.model,
              "extract_model": extract_llm.model, "extract_format_errors": extract_errors,
              "code": code, "exam": exam, "conditions": conditions_hash, **summarize(rows)}
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
