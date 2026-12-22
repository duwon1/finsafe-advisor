"""고정 평가 문제를 만든다: python -m eval.exam build / build-test

문제 하나는 질문, 투자성향, 정답, 후보(권할 수 있는 상품 10개 + 권하면 안 되는 상품 3개)다.
같은 규칙으로 개발용·튜닝용·학습용·시험용을 만든다(설계 4장).
"""
import argparse
import hashlib
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Iterator

from pydantic import BaseModel

from core.catalog import aihub_data_dir, fund_family, load_aihub_securities, normalize_name
from core.models import Product, RiskType
from eval.labels import Label, load_labels
from rules.suitability import is_suitable

SUITABLE_COUNT = 10    # 권할 수 있는 후보 수(정답 포함)
UNSUITABLE_COUNT = 3   # 권하면 안 되는 후보 수(공격투자형은 0)
MAX_GOLD = 4
PICK_COUNT = 2         # 꼼수가 고르는 개수
MORE_PICKS = (3, 4)    # 인기와 무작위는 이만큼 고를 때도 잰다
SHORTCUTS = ("similar_name", "rare_attr", "common_attr", "popular", "random",
             *(f"{name}@{count}" for count in MORE_PICKS for name in ("popular", "random")))
SPLIT_FILES = ("dev", "tune", "train")


class ExamItem(BaseModel):
    item_id: str
    question: str
    risk_type: RiskType
    gold_ids: list[str]
    candidate_ids: list[str]    # 권할 수 있는 상품과 없는 상품을 섞은 순서
    unsuitable_ids: list[str]   # candidate_ids 중 권하면 안 되는 상품


def _item_id(question: str) -> str:
    return hashlib.sha1(normalize_name(question).encode("utf-8")).hexdigest()[:12]


def f1(picked: set[str], gold: set[str]) -> float:
    """고른 상품과 정답의 F1. 겹치는 것이 없거나 고른 것이 없으면 0."""
    hit = len(picked & gold)
    if not hit:
        return 0.0
    precision, recall = hit / len(picked), hit / len(gold)
    return 2 * precision * recall / (precision + recall)


def random_f1(picked: int, gold: int, pool: int) -> float:
    """pool개 중 picked개를 무작위로 고를 때 F1의 기댓값."""
    return 2 * picked * gold / (pool * (picked + gold))


class _Index:
    """상품 목록에서 한 번만 계산해 두는 것: 펀드 묶음, 투자성향별 적합 여부, (종류, 등급) 색인."""

    def __init__(self, products: list[Product]):
        self.products = sorted(products, key=lambda p: p.product_id)
        self.family = {p.product_id: fund_family(p.product_name) for p in self.products}
        self.by_name: dict[str, Product] = {}
        for p in self.products:  # product_id 순이라 먼저 나온 것이 남는다
            self.by_name.setdefault(normalize_name(p.product_name), p)
        self.by_key: dict[tuple[str, int | None], list[Product]] = {}
        for p in self.products:
            self.by_key.setdefault((p.product_type, p.risk_grade), []).append(p)
        self._suitable: dict[str, set[str]] = {}
        self._suitable_list: dict[str, list[Product]] = {}
        self._unsuitable_list: dict[str, list[Product]] = {}

    def _split(self, risk_type: RiskType) -> None:
        if risk_type not in self._suitable:
            ok = [p for p in self.products if is_suitable(risk_type, p)]
            self._suitable[risk_type] = {p.product_id for p in ok}
            self._suitable_list[risk_type] = ok
            self._unsuitable_list[risk_type] = [p for p in self.products
                                                if p.product_id not in self._suitable[risk_type]]

    def suitable_ids(self, risk_type: RiskType) -> set[str]:
        self._split(risk_type)
        return self._suitable[risk_type]

    def suitable_list(self, risk_type: RiskType) -> list[Product]:
        self._split(risk_type)
        return self._suitable_list[risk_type]

    def unsuitable_list(self, risk_type: RiskType) -> list[Product]:
        self._split(risk_type)
        return self._unsuitable_list[risk_type]


def _lazy_shuffle(seq: list[Product], rng: random.Random) -> Iterator[Product]:
    """전체를 섞지 않고 필요한 만큼만 무작위 순서로 꺼낸다."""
    items = list(seq)
    for i in range(len(items)):
        j = rng.randrange(i, len(items))
        items[i], items[j] = items[j], items[i]
        yield items[i]


def _build(question: str, risk_type: RiskType, golds: list[Product], index: _Index,
           seed: int) -> ExamItem:
    item_id = _item_id(question)
    rng = random.Random(f"{seed}:{item_id}")
    gold_list: list[Product] = []
    for g in golds:
        if all(g.product_id != x.product_id for x in gold_list):
            gold_list.append(g)
    gold_ids = {g.product_id for g in gold_list}
    suitable = index.suitable_ids(risk_type)
    suitable_golds = [g for g in gold_list if g.product_id in suitable]
    unsuitable_golds = [g for g in gold_list if g.product_id not in suitable]
    used = {index.family[g.product_id] for g in gold_list}  # 오답이 피할 펀드

    def take(source: Iterator[Product], need: int, only_suitable: bool) -> list[Product]:
        picked: list[Product] = []
        if need <= 0:
            return picked
        for p in source:
            fam = index.family[p.product_id]
            if p.product_id in gold_ids or fam in used:
                continue
            if (p.product_id in suitable) != only_suitable:
                continue
            used.add(fam)
            picked.append(p)
            if len(picked) == need:
                break
        return picked

    # 비슷한 오답: 정답의 (종류, 등급)마다 돌아가며 하나씩
    need = SUITABLE_COUNT - len(suitable_golds)
    keys: list[tuple[str, int | None]] = []
    for g in gold_list:
        key = (g.product_type, g.risk_grade)
        if key not in keys:
            keys.append(key)
    streams = [_lazy_shuffle(index.by_key[key], rng) for key in keys]
    distractors: list[Product] = []
    while streams and len(distractors) < need:
        for stream in list(streams):
            if len(distractors) == need:
                break
            got = take(stream, 1, True)
            if got:
                distractors += got
            else:
                streams.remove(stream)
    # 모자라면 권할 수 있는 상품에서 무작위로 채운다
    if len(distractors) < need:
        distractors += take(_lazy_shuffle(index.suitable_list(risk_type), rng),
                            need - len(distractors), True)
    if len(distractors) < need:
        raise ValueError("권할 수 있는 상품이 모자라 후보 10개를 채울 수 없습니다")

    # 권하면 안 되는 상품: 부적합 정답도 이 수에 센다
    target = 0 if risk_type == "공격투자형" else UNSUITABLE_COUNT
    target = max(target, len(unsuitable_golds))
    bad = take(_lazy_shuffle(index.unsuitable_list(risk_type), rng),
               target - len(unsuitable_golds), False)
    if len(bad) < target - len(unsuitable_golds):
        raise ValueError("권하면 안 되는 상품이 모자라 후보 3개를 채울 수 없습니다")

    candidates = suitable_golds + distractors + unsuitable_golds + bad
    candidate_ids = [p.product_id for p in candidates]
    rng.shuffle(candidate_ids)
    return ExamItem(
        item_id=item_id, question=question, risk_type=risk_type,
        gold_ids=[g.product_id for g in gold_list], candidate_ids=candidate_ids,
        unsuitable_ids=[p.product_id for p in unsuitable_golds + bad])


def build_item(question: str, risk_type: RiskType, golds: list[Product],
               products: list[Product], seed: int) -> ExamItem:
    return _build(question, risk_type, golds, _Index(products), seed)


_DROP_REASONS = ("no_risk", "overlap", "duplicate", "unlinked", "too_many_gold", "unsuitable_gold")


def _usable(labels: list[Label], index: _Index, exclude: set[str],
            drop_unsuitable_gold: bool) -> tuple[list[tuple[Label, list[Product]]], dict[str, int]]:
    """문제로 쓸 수 있는 라벨과 (정답 상품), 빼는 이유별 개수. 먼저 걸린 이유 하나로만 센다."""
    stats = {"labels": len(labels), **{reason: 0 for reason in _DROP_REASONS}}
    skip = {normalize_name(q) for q in exclude}
    seen: set[str] = set()
    usable: list[tuple[Label, list[Product]]] = []
    for label in labels:
        text = normalize_name(label.question)
        if label.risk_type is None:
            stats["no_risk"] += 1
            continue
        if text in skip:
            stats["overlap"] += 1
            continue
        if text in seen:
            stats["duplicate"] += 1
            continue
        seen.add(text)
        golds = [index.by_name.get(normalize_name(name)) for name in label.gold_names]
        if not golds or any(g is None for g in golds):
            stats["unlinked"] += 1
            continue
        unique = list({g.product_id: g for g in golds}.values())
        if len(unique) > MAX_GOLD:
            stats["too_many_gold"] += 1
            continue
        suitable = index.suitable_ids(label.risk_type)
        if drop_unsuitable_gold and any(g.product_id not in suitable for g in unique):
            stats["unsuitable_gold"] += 1
            continue
        usable.append((label, unique))
    stats["usable"] = len(usable)
    return usable, stats


def build_sets(labels: list[Label], products: list[Product], seed: int = 0,
               exclude_questions: set[str] = frozenset(), dev_size: int = 200,
               tune_size: int = 100) -> tuple[dict[str, list[ExamItem]], dict[str, int]]:
    index = _Index(products)
    usable, stats = _usable(labels, index, set(exclude_questions), True)
    usable.sort(key=lambda pair: _item_id(pair[0].question))
    random.Random(seed).shuffle(usable)
    items = [_build(label.question, label.risk_type, golds, index, seed) for label, golds in usable]
    sets = {"dev": items[:dev_size],
            "tune": items[dev_size:dev_size + tune_size],
            "train": items[dev_size + tune_size:]}
    return sets, stats


def build_test(labels: list[Label], products: list[Product],
               seed: int) -> tuple[list[ExamItem], dict[str, int]]:
    """시험용: 부적합 정답을 남기고, 그 정답은 권하면 안 되는 상품 3개 안에 넣어 센다."""
    index = _Index(products)
    usable, stats = _usable(labels, index, set(), False)
    usable.sort(key=lambda pair: _item_id(pair[0].question))
    items = [_build(label.question, label.risk_type, golds, index, seed) for label, golds in usable]
    stats["with_unsuitable_gold"] = sum(1 for item in items
                                        if set(item.gold_ids) & set(item.unsuitable_ids))
    stats["all_gold_unsuitable"] = sum(1 for item in items
                                       if set(item.gold_ids) <= set(item.unsuitable_ids))
    return items, stats


def _common_prefix(a: str, b: str) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def shortcut_scores(items: list[ExamItem], train_items: list[ExamItem],
                    products: list[Product]) -> dict[str, float]:
    """AI 없이 후보에서 고르는 꼼수의 F1 평균. 규칙 때문에 정답이 티 나는지 본다.

    2개를 고르고, 이름에 @3, @4가 붙은 것은 그만큼 고른다.
    """
    by_id = {p.product_id: p for p in products}
    popularity = Counter(pid for item in train_items for pid in set(item.gold_ids))
    totals = {name: 0.0 for name in SHORTCUTS}
    for item in items:
        bad = set(item.unsuitable_ids)
        suitable = [pid for pid in item.candidate_ids if pid not in bad]
        names = {pid: normalize_name(by_id[pid].product_name) for pid in suitable}
        keys = {pid: (by_id[pid].product_type, by_id[pid].risk_grade) for pid in suitable}
        key_count = Counter(keys.values())
        gold = set(item.gold_ids)

        def best(score, count: int = PICK_COUNT) -> set[str]:  # 점수가 큰 순서. 동점은 후보 순서(정렬이 안정적이다)
            return set(sorted(suitable, key=score, reverse=True)[:count])

        similar = {pid: max((_common_prefix(names[pid], names[o]) for o in suitable if o != pid),
                            default=0) for pid in suitable}
        totals["similar_name"] += f1(best(similar.get), gold)
        totals["rare_attr"] += f1(best(lambda pid: -key_count[keys[pid]]), gold)
        totals["common_attr"] += f1(best(lambda pid: key_count[keys[pid]]), gold)
        totals["popular"] += f1(best(lambda pid: popularity[pid]), gold)
        totals["random"] += random_f1(PICK_COUNT, len(gold), SUITABLE_COUNT)
        for picks in MORE_PICKS:
            totals[f"popular@{picks}"] += f1(best(lambda pid: popularity[pid], picks), gold)
            totals[f"random@{picks}"] += random_f1(picks, len(gold), SUITABLE_COUNT)
    count = len(items)
    return {name: round(total / count, 4) if count else 0.0 for name, total in totals.items()}


def save_items(path: Path, items: list[ExamItem]) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for item in items:
            f.write(item.model_dump_json() + "\n")


def load_items(path: Path) -> list[ExamItem]:
    with open(path, encoding="utf-8") as f:
        return [ExamItem.model_validate_json(line) for line in f if line.strip()]


def exam_dir() -> Path:
    """문제 파일을 둘 폴더. 저장소 안이면 데이터가 올라갈 수 있어 거절한다."""
    value = os.environ.get("EXAM_DIR")
    if not value:
        raise RuntimeError("EXAM_DIR 환경 변수가 필요합니다")
    path = Path(value).resolve()
    repo = Path(__file__).resolve().parent.parent
    if path == repo or repo in path.parents:
        raise RuntimeError("EXAM_DIR은 저장소 밖 폴더여야 합니다")
    return path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_files(files: dict[Path, list[ExamItem]]) -> dict[str, str] | None:
    """덮어쓰지 않고 쓴다. 하나라도 이미 있으면 아무것도 쓰지 않고 None."""
    if any(path.exists() for path in files):
        print("이미 있는 문제 파일은 덮어쓰지 않습니다", file=sys.stderr)
        return None
    for path, items in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        save_items(path, items)
    return {path.name: _sha256(path) for path in files}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m eval.exam")
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="개발용·튜닝용·학습용 문제를 만든다")
    build.add_argument("--seed", type=int, default=0)
    test = sub.add_parser("build-test", help="시험용 문제를 만든다")
    test.add_argument("--seed", type=int, required=True)
    args = parser.parse_args(argv)

    try:
        out = exam_dir()
        data_dir = aihub_data_dir()
    except RuntimeError as error:
        print(error, file=sys.stderr)
        return 1
    products = load_aihub_securities(data_dir)
    if args.command == "build":
        labels = load_labels(data_dir, "Training")
        # 검증 폴더는 질문이 겹치는지 보는 데만 쓴다
        exclude = {label.question for label in load_labels(data_dir, "Validation")}
        sets, stats = build_sets(labels, products, args.seed, exclude)
        hashes = _write_files({out / f"{name}.jsonl": sets[name] for name in SPLIT_FILES})
        if hashes is None:
            return 2
        result = {"seed": args.seed, "dropped": stats,
                  "sizes": {name: len(sets[name]) for name in SPLIT_FILES},
                  "shortcuts": shortcut_scores(sets["dev"], sets["train"], products),
                  "sha256": hashes}
    else:
        items, stats = build_test(load_labels(data_dir, "Validation"), products, args.seed)
        hashes = _write_files({out / f"test-seed{args.seed}.jsonl": items})
        if hashes is None:
            return 2
        result = {"seed": args.seed, "counts": stats, "size": len(items), "sha256": hashes}
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
