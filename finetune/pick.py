"""Gemma에게 상품 번호만 답하게 가르칠 자료를 만들고, 같은 글로 채점한다(설계: docs/specs/2026-12-24-gemma-finetune.md).

  python -m finetune.pick build --out 폴더 --limit 600          학습 자료 (데이터가 모두 있는 PC에서)
  python -m finetune.pick score --items 파일 --rows 파일 --model 이름 --limit 600

학습할 때와 쓸 때의 글이 다르면 안 되므로 글은 pick_prompt 한 곳에서만 만든다. 화면에는 개수와 점수만 찍는다.
"""
import argparse
import json
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pydantic import BaseModel

from agents.llm import LLM, LLMOutputError, OllamaLLM
from agents.recommender import MAX_RECOMMENDATIONS
from core.catalog import aihub_data_dir, load_aihub_securities, normalize_name
from core.models import Product, RiskType
from eval.exam import ExamItem, _build, _Index, exam_dir, f1, load_items, random_f1
from eval.labels import Label, _gold_names
from eval.score import ScoreError, read_jsonl
from finetune.build import _jsonl, _sha256, _validation_hashes, _write, question_hash
from finetune.gemma_data import to_gemma
from finetune.sft import SftExample, render_prompt

OPEN_KINDS = ("고객특성", "상품_비교")   # 투자성향이 적혀 있지 않은 증권 문제의 폴더 이름
SEED = 0   # 전부터 쓰던 문제를 만들 때와 같다

PICK_SYSTEM_PROMPT = (
    "당신은 금융 상담 보조 도구입니다. 고객의 질문을 읽고, 번호가 붙은 후보 상품 중에서 그 고객에게 가장 잘 맞는 상품을 고르세요.\n"
    "- 후보가 3개 이상이면 2개나 3개를 고르세요.\n"
    "- 고른 상품의 번호만 JSON으로 답하세요. 설명은 쓰지 마세요.\n"
    '- 모양: {"picks": [번호, 번호]}')


class PickItem(BaseModel):
    item_id: str
    question: str
    risk_type: RiskType | None   # 질문에 투자성향이 없으면 None
    gold_ids: list[str]
    shown_ids: list[str]         # 보여 주는 순서. 고객이 살 수 없는 상품은 이미 뺐다


class PickOutput(BaseModel):
    picks: list[int]


class PickRow(BaseModel):
    item_id: str
    model: str
    limit: int
    risk_type: RiskType | None
    picked_ids: list[str]
    f1: float
    f1_random: float
    format_error: bool
    seconds: float


def pick_prompt(item: PickItem, by_id: dict[str, Product], limit: int) -> str:
    lines = [f"고객 투자성향: {item.risk_type or '진단 결과 없음'}", f"고객 질문: {item.question}", "", "후보 상품:"]
    for number, pid in enumerate(item.shown_ids, 1):
        p = by_id[pid]
        lines += [f"{number}번 상품", f"  이름: {p.product_name}", f"  위험등급: {p.risk_grade or '해당 없음'}",
                  f"  설명: {p.description[:limit]}"]
    return "\n".join(lines)


def format_picks(numbers: list[int]) -> str:
    return json.dumps({"picks": numbers})


def example(item: PickItem, by_id: dict[str, Product], limit: int) -> SftExample:
    if not item.gold_ids or not set(item.gold_ids) <= set(item.shown_ids):
        raise ScoreError("정답이 보기에 없는 문항이 있습니다")
    numbers = [n for n, pid in enumerate(item.shown_ids, 1) if pid in item.gold_ids]
    return SftExample(item_id=item.item_id, answer=format_picks(numbers),
                      prompt=to_gemma(render_prompt(PICK_SYSTEM_PROMPT, pick_prompt(item, by_id, limit))))


def from_exam(item: ExamItem) -> PickItem:
    return PickItem(**item.model_dump(include={"item_id", "question", "risk_type", "gold_ids"}),
                    shown_ids=[pid for pid in item.candidate_ids if pid not in item.unsuitable_ids])


def open_items(labels: list[Label], products: list[Product], exam_hashes: set[str]) -> tuple[list[PickItem], dict[str, int]]:
    """투자성향이 없는 문제에 보기 10개를 붙인다. 성향이 없으니 모든 등급을 살 수 있는 공격투자형의 규칙으로 만든다."""
    index = _Index(products)
    made, dropped = [], {"unlinked": 0}
    for label in labels:
        if question_hash(label.question) in exam_hashes:
            raise ScoreError("시험 문제와 같은 질문이 새 문제에 있습니다")
        golds = [index.by_name.get(normalize_name(name)) for name in label.gold_names]
        if not golds or None in golds:
            dropped["unlinked"] += 1
            continue
        item = from_exam(_build(label.question, "공격투자형", golds, index, SEED))
        made.append(item.model_copy(update={"risk_type": None}))
    return made, dropped


def load_open_labels(data_dir: Path) -> list[Label]:
    labels = []
    for path in sorted((data_dir / "Training" / "02.라벨링데이터").rglob("*.json")):
        if any(kind in path.parent.name for kind in OPEN_KINDS):
            record = json.loads(path.read_text(encoding="utf-8-sig"))
            labels.append(Label(question=record["question"], risk_type=None, gold_names=_gold_names(record["product_names"])))
    return labels


def build(out: Path, limit: int, kept_out: Path) -> dict:
    """kept_out: 비교용 문제 파일. 여기 있는 문제는 배우지 않는다. 설정용(tune)은 학습 중의 오차를 재는 데만 쓴다."""
    products = load_aihub_securities(aihub_data_dir())
    by_id = {p.product_id: p for p in products}
    sets = {name: load_items(exam_dir() / f"{name}.jsonl") for name in ("dev", "tune", "train")}
    compared = read_jsonl(kept_out, ExamItem)
    apart = {i.item_id for i in [*compared, *sets["dev"], *sets["tune"]]}
    exams = {question_hash(i.question) for i in [*compared, *sets["dev"], *sets["tune"]]} | _validation_hashes()
    known = [from_exam(i) for i in sets["train"] if i.item_id not in apart]
    opened, dropped = open_items(load_open_labels(aihub_data_dir()), products, exams)
    items = {"train": [*known, *opened], "tune": [from_exam(i) for i in sets["tune"]]}
    if len({i.item_id for i in items["train"]}) != len(items["train"]) or {i.item_id for i in items["train"]} & apart:
        raise ScoreError("학습 문항이 서로 겹치거나 시험 문항과 겹칩니다")
    out.mkdir(parents=True)   # 있던 자료 위에 쓰지 않는다
    files = {}
    for name, chosen in items.items():
        content = _jsonl([example(i, by_id, limit) for i in chosen])
        _write(out / f"{name}.sft.jsonl", content)
        files[f"{name}.sft.jsonl"] = {"sha256": _sha256(content.encode("utf-8")), "n": len(chosen)}
    for name, chosen in {**items, "compare": [from_exam(i) for i in compared], "dev": [from_exam(i) for i in sets["dev"]]}.items():
        _write(out / f"{name}.items.jsonl", _jsonl(chosen))
    _write(out / "manifest.json", json.dumps({"files": files, "frame": "gemma4", "answer": "picks", "limit": limit},
                                             ensure_ascii=False, indent=2) + "\n")
    return {"known": len(known), "opened": len(opened), **dropped, "train": len(items["train"]), "tune": len(items["tune"]),
            "compare": len(compared), "gold": dict(sorted(Counter(len(i.gold_ids) for i in items["train"]).items())),
            "shown": dict(Counter(len(i.shown_ids) for i in items["train"]))}


def score_item(item: PickItem, by_id: dict[str, Product], llm: LLM, limit: int, model: str) -> PickRow:
    started = time.monotonic()
    try:
        numbers = list(dict.fromkeys(llm.chat_json(PICK_SYSTEM_PROMPT, pick_prompt(item, by_id, limit), PickOutput).picks))
        wrong = any(not 1 <= n <= len(item.shown_ids) for n in numbers)
    except LLMOutputError:
        numbers, wrong = [], True
    picked = [] if wrong else [item.shown_ids[n - 1] for n in numbers[:MAX_RECOMMENDATIONS]]
    return PickRow(item_id=item.item_id, model=model, limit=limit, risk_type=item.risk_type, picked_ids=picked,
                   f1=f1(set(picked), set(item.gold_ids)), format_error=wrong,
                   f1_random=random_f1(max(1, len(picked)), len(item.gold_ids), len(item.shown_ids)),
                   seconds=round(time.monotonic() - started, 3))


def score_items(items: list[PickItem], by_id: dict[str, Product], llm: LLM, limit: int, path: Path, model: str,
                workers: int = 1) -> list[PickRow]:
    """문항마다 파일에 덧붙인다. 끝난 문항은 건너뛴다."""
    done = {row.item_id: row for row in read_jsonl(path, PickRow)} if path.exists() else {}
    if any((row.model, row.limit) != (model, limit) for row in done.values()):
        raise ScoreError("다른 모델이나 다른 글 길이로 채점한 파일입니다")
    lock = threading.Lock()

    def work(item: PickItem) -> None:
        row = score_item(item, by_id, llm, limit, model)
        with lock, path.open("a", encoding="utf-8", newline="\n") as file:
            file.write(row.model_dump_json() + "\n")
            done[item.item_id] = row

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(work, [i for i in items if i.item_id not in done]))
    return [done[i.item_id] for i in items]


def summary(rows: list[PickRow]) -> dict:
    def mean(values) -> float:
        values = list(values)
        return round(sum(values) / len(values), 4) if values else 0.0

    kinds = sorted({r.risk_type or "없음" for r in rows})
    return {"n": len(rows), "f1": mean(r.f1 for r in rows), "f1_random": mean(r.f1_random for r in rows),
            "picked": mean(len(r.picked_ids) for r in rows), "format_error": sum(r.format_error for r in rows),
            "seconds": mean(r.seconds for r in rows),
            "by_risk_type": {k: {"n": sum((r.risk_type or "없음") == k for r in rows),
                                 "f1": mean(r.f1 for r in rows if (r.risk_type or "없음") == k)} for k in kinds}}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m finetune.pick")
    commands = parser.add_subparsers(dest="command", required=True)
    making = commands.add_parser("build")
    making.add_argument("--out", type=Path, required=True)
    making.add_argument("--compare", type=Path, required=True, help="비교용 286문제 파일. 배우지 않게 뺀다")
    scoring = commands.add_parser("score")
    scoring.add_argument("--items", type=Path, required=True)
    scoring.add_argument("--rows", type=Path, required=True)
    scoring.add_argument("--model", required=True)
    scoring.add_argument("--first", type=int, default=None, help="앞에서부터 N문항만")
    scoring.add_argument("--workers", type=int, default=1)
    for command in (making, scoring):
        command.add_argument("--limit", type=int, required=True, help="상품 설명을 앞에서부터 몇 글자 보여 줄지")
    args = parser.parse_args(argv)
    try:
        if args.command == "build":
            result = build(args.out, args.limit, args.compare)
        else:
            by_id = {p.product_id: p for p in load_aihub_securities(aihub_data_dir())}
            items = read_jsonl(args.items, PickItem)[:args.first]
            result = summary(score_items(items, by_id, OllamaLLM(args.model), args.limit, args.rows, args.model, args.workers))
    except (ScoreError, FileNotFoundError, FileExistsError) as error:
        print(error, file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
