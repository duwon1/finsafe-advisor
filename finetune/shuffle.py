"""완성된 학습 자료에, 상품 순서만 섞은 문항을 하나씩 더한다: python -m finetune.shuffle --out 폴더

같은 글을 두 바퀴 배우는 대신 두 배가 된 자료를 한 바퀴 배우게 하려는 것이다(FT_MAX_EPOCHS=1).
audit을 통과한 자료만 받는다. 화면에는 개수만 찍는다.
"""
import argparse
import json
import random
import sys
from pathlib import Path

from agents.recommender import RECOMMEND_SYSTEM_PROMPT, RecommenderOutput
from core.models import Product
from eval.exam import ExamItem
from eval.score import ScoreError
from finetune.build import (
    SETS, Data, _answer_problems, _job, _jsonl, _load_data, _load_products, _read_examples, _sft_dir, _sha256, _write)
from finetune.sft import SftExample, exam_user_prompt, format_answer, render_prompt


def reorder(item: ExamItem) -> ExamItem:
    """모델이 보는 상품의 순서가 달라질 때까지 섞는다. 문항마다 늘 같은 순서가 나온다."""
    def shown(ids: list[str]) -> list[str]:
        return [pid for pid in ids if pid not in item.unsuitable_ids]

    if len(shown(item.candidate_ids)) < 2:
        raise ScoreError("상품이 하나뿐이라 순서를 섞을 수 없는 문항이 있습니다")
    rng = random.Random(f"shuffle-{item.item_id}")
    ids = list(item.candidate_ids)
    while shown(ids) == shown(item.candidate_ids):
        rng.shuffle(ids)
    return item.model_copy(update={"candidate_ids": ids})


def shuffled_copy(example: SftExample, item: ExamItem, data: Data, by_id: dict[str, Product],
                  min_reasons: int) -> SftExample:
    item = reorder(item)
    job = _job(item, data.conditions[item.item_id], by_id)
    written = {r.product_id: r for r in RecommenderOutput.model_validate_json(example.answer).recommendations}
    answer = format_answer([written[pid] for pid in job.golds])
    problems = _answer_problems(answer, job, by_id, min_reasons)
    if problems:
        raise ScoreError(f"순서를 섞은 답이 규칙에 걸립니다: {', '.join(sorted(problems))}")
    return SftExample(item_id=f"{item.item_id}#2", answer=answer,
                      prompt=render_prompt(RECOMMEND_SYSTEM_PROMPT, exam_user_prompt(item, job.conditions, by_id)))


def build(out: Path) -> dict:
    folder = _sft_dir()
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    contents = {f"{name}.sft.jsonl": (folder / f"{name}.sft.jsonl").read_bytes() for name in SETS}
    if any(_sha256(content) != manifest["files"][name]["sha256"] for name, content in contents.items()):
        raise ScoreError("학습 자료가 manifest.json과 다릅니다. audit을 다시 돌리세요")
    report = json.loads((folder / "train.report.json").read_text(encoding="utf-8"))
    by_id = _load_products()
    data = _load_data("train", report["model"], by_id)
    items = {item.item_id: item for item in data.items}
    examples, _ = _read_examples(contents["train.sft.jsonl"])
    copies = [shuffled_copy(e, items[e.item_id], data, by_id, report.get("min_reasons", 1)) for e in examples]
    content = _jsonl([*examples, *copies])
    train = {"sha256": _sha256(content.encode("utf-8")), "n": len(examples) + len(copies)}
    out.mkdir(parents=True, exist_ok=True)
    _write(out / "train.sft.jsonl", content)
    (out / "tune.sft.jsonl").write_bytes(contents["tune.sft.jsonl"])
    _write(out / "manifest.json", json.dumps(
        {**manifest, "shuffled": True, "files": {**manifest["files"], "train.sft.jsonl": train}},
        ensure_ascii=False, indent=2) + "\n")   # 다 끝났다는 표시라 맨 마지막이다
    return {"original": len(examples), "shuffled": len(copies), "n": train["n"]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m finetune.shuffle")
    parser.add_argument("--out", type=Path, required=True, help="새 학습 자료를 쓸 폴더")
    args = parser.parse_args(argv)
    try:
        result = build(args.out)
    except (ScoreError, FileNotFoundError) as error:
        print(error, file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
