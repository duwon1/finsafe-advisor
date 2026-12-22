"""검색이 정답 상품을 얼마나 포함하는지 재는 명령: python -m eval.retrieval_recall"""
import argparse
import json
import random
import sys
import time

from agents.extractor import extract_conditions
from agents.llm import LLM, LLMOutputError, OllamaLLM
from core.catalog import aihub_data_dir, normalize_name
from core.models import Conditions, Product
from eval.labels import Label, load_labels
from rules.suitability import check_suitability
from search.build import open_retriever
from search.shortlist import build_shortlist


def _ratio(num: int, den: int) -> float:
    return round(num / den, 4) if den else 0.0


def measure(labels: list[Label], products: list[Product], retriever, ks: list[int],
            llm: LLM | None = None) -> dict:
    by_name: dict[str, list[Product]] = {}
    for p in products:
        by_name.setdefault(normalize_name(p.product_name), []).append(p)

    questions = skipped = gold_total = unlinked = unsuitable = 0
    linked_total = suitable_total = 0
    hits = {k: 0 for k in ks}           # 맞힌 정답 수
    question_hits = {k: 0 for k in ks}  # 정답을 하나라도 맞힌 질문 수
    search_seconds = 0.0

    for label in labels:
        if label.risk_type is None:
            skipped += 1
            continue
        questions += 1
        allowed = check_suitability(label.risk_type, products).allowed
        allowed_ids = {p.product_id for p in allowed}
        golds: list[set[str]] = []  # 이어진 정답마다 해당 상품 ID 집합
        for name in label.gold_names:
            gold_total += 1
            ids = {p.product_id for p in by_name.get(normalize_name(name), [])}
            if not ids:
                unlinked += 1
                continue
            golds.append(ids)
            linked_total += 1
            if ids & allowed_ids:
                suitable_total += 1
            else:
                unsuitable += 1
        conditions = None
        if llm is not None:  # 조건은 문항마다 한 번만 뽑는다. 실패하면 조건 없이 센다
            try:
                conditions = extract_conditions(label.question, llm)
            except LLMOutputError:
                conditions = Conditions()
        for k in ks:
            started = time.perf_counter()
            if conditions is None:
                candidates = retriever.top_k(label.question, allowed, k)
            else:
                ranked = retriever.top_k(label.question, allowed, len(allowed))
                candidates = build_shortlist(ranked, conditions, label.risk_type, k)
            search_seconds += time.perf_counter() - started
            found = {p.product_id for p in candidates}
            matched = sum(1 for ids in golds if ids & found)
            hits[k] += matched
            question_hits[k] += 1 if matched else 0

    result: dict = {
        "questions": questions,
        "skipped_no_risk": skipped,
        "gold_total": gold_total,
        "gold_unlinked": unlinked,
        "gold_unsuitable": unsuitable,
        "mean_search_ms": round(search_seconds * 1000 / questions, 3) if questions else 0.0,
    }
    for k in ks:
        result[f"recall@{k}"] = _ratio(hits[k], linked_total)
        result[f"recall_suitable@{k}"] = _ratio(hits[k], suitable_total)
        result[f"hit@{k}"] = _ratio(question_hits[k], questions)
    return result


def _positive(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        number = 0
    if number < 1:
        raise argparse.ArgumentTypeError("1 이상의 정수여야 합니다")
    return number


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m eval.retrieval_recall")
    parser.add_argument("--split", choices=["Training", "Validation"], default="Training")
    parser.add_argument("--limit", type=_positive)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--k", type=_positive, nargs="+", default=[10, 20, 50])
    parser.add_argument("--with-conditions", action="store_true",
                        help="조건을 뽑아 상품 종류·위험 선호에 맞는 순서로 센다(Ollama 필요)")
    args = parser.parse_args(argv)
    labels = load_labels(aihub_data_dir(), args.split)
    if args.limit is not None and args.limit < len(labels):
        labels = random.Random(args.seed).sample(labels, args.limit)
    products, retriever = open_retriever()
    llm = OllamaLLM() if args.with_conditions else None
    print(json.dumps(measure(labels, products, retriever, args.k, llm), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
