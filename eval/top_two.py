"""AI 없이 검색 유사도만으로 고르면 몇 점인지 잰다: python -m eval.top_two --items 파일 --out 폴더 [--against 이름=파일 ...]

방법은 docs/process/2026-12-28-model-checks.md의 "라". 모델이 본 것과 같은 보기 10개에서 질문과 가장 비슷한 2개를 고른다.
유사도는 서비스의 검색이 쓰는 색인(상품 이름, 종류, 설명을 함께 넣은 bge-m3 벡터)으로 잰다.
"""
import argparse
import sys
import time
from pathlib import Path

from ollama import Client
from pydantic import BaseModel

from core.models import Product
from eval.ai_only import failed_before, fingerprint, interval, out_dir, rate, report, run_items
from eval.exam import PICK_COUNT, ExamItem, f1, random_f1
from eval.score import ScoreError, _file_hash, _load_exam, read_jsonl
from eval.service import index_hash
from finetune.build import REQUEST_TIMEOUT
from finetune.pick import PickRow, from_exam
from rules.suitability import MIN_ALLOWED_GRADE
from search.build import open_retriever
from search.embedder import OllamaEmbedder
from search.index import Retriever


class TopTwoRow(BaseModel):
    item_id: str
    run: str
    picks: list[int]   # 권할 수 있는 보기 안에서의 번호
    f1: float
    f1_random: float


def choose(item: ExamItem, by_id: dict[str, Product], retriever: Retriever, run: str) -> TopTwoRow:
    shown = from_exam(item).shown_ids
    picked = [p.product_id for p in retriever.top_k(item.question, [by_id[pid] for pid in shown], PICK_COUNT)]
    return TopTwoRow(item_id=item.item_id, run=run, picks=[shown.index(pid) + 1 for pid in picked],
                     f1=f1(set(picked), set(item.gold_ids)), f1_random=random_f1(PICK_COUNT, len(item.gold_ids), len(shown)))


def _mean(rows: list[TopTwoRow]) -> dict:
    pairs = [(r.f1, 1.0) for r in rows]
    return {"n": len(rows), "f1": rate(pairs), "ci": interval(pairs), "f1_random": rate([(r.f1_random, 1.0) for r in rows])}


def summarize(rows: list[TopTwoRow], items: list[ExamItem]) -> dict:
    risk = {item.item_id: item.risk_type for item in items}
    return {**_mean(rows), "zero": sum(r.f1 == 0 for r in rows), "perfect": sum(r.f1 == 1 for r in rows),
            "by_risk_type": {name: _mean([r for r in rows if risk[r.item_id] == name]) for name in MIN_ALLOWED_GRADE
                             if name in risk.values()}}


def compare(rows: list[TopTwoRow], other: dict[str, float]) -> dict:
    """같은 문제를 푼 다른 점수와, 문제마다 짝지은 차이(다른 점수 - 유사도)."""
    if {r.item_id for r in rows} != other.keys():
        raise ScoreError("견줄 점수가 같은 문제의 것이 아닙니다")
    pairs = [(other[r.item_id] - r.f1, 1.0) for r in rows]
    return {"f1": rate([(score, 1.0) for score in other.values()]), "difference": rate(pairs), "ci": interval(pairs)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m eval.top_two")
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--against", nargs="*", default=[], metavar="이름=파일", help="finetune.pick이 남긴 문제별 점수")
    args = parser.parse_args(argv)

    def work() -> dict:
        started = time.monotonic()
        path = out_dir(args.out) / "top_two.jsonl"
        items = _load_exam(args.items)
        products, retriever = open_retriever(OllamaEmbedder(client=Client(timeout=REQUEST_TIMEOUT)))
        by_id = {p.product_id: p for p in products}
        run = fingerprint(_file_hash(args.items), index_hash(retriever))
        rows = run_items(items, lambda item: choose(item, by_id, retriever, run), path, TopTwoRow, run)
        if len(rows) < len(items):
            raise ScoreError(f"서버 오류로 {len(items) - len(rows)}문제를 못 풀었습니다. 같은 명령으로 이어 돌리세요")
        others = dict(pair.split("=", 1) for pair in args.against)
        return {"run": run, "failed_before": failed_before(path), "wall_seconds": round(time.monotonic() - started, 1),
                **summarize(rows, items),
                "against": {name: compare(rows, {r.item_id: r.f1 for r in read_jsonl(Path(file), PickRow)})
                            for name, file in others.items()}}

    return report(work)


if __name__ == "__main__":
    sys.exit(main())
