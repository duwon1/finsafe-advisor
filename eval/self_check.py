"""처음 보는 상품에서 맞는 말과 틀린 말을 가리는지 재는 시험: python -m eval.self_check --part dev --out FILE

화면에는 개수만 찍고, 문장별 결과는 파일에 남긴다.
상품과 문장(fixtures/unseen_products.json)은 우리 코드와 지시문을 보지 않은 AI가 쓰고, 다른 AI가 정답을 모른 채 확인했다.
dev와 old는 지시문을 고칠 때 쓴다. test는 첫 시험(불합격), final은 고친 뒤의 마지막 시험이다. 시험은 한 번씩만 잰다(설계 6장, 11장).
"""
import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from agents.llm import LLM, OllamaLLM
from agents.self_check import self_check
from core.fixtures import FIXTURES_DIR
from core.models import Product, Reason, Recommendation
from eval.checker import load_trap_data, quote_for
from rules.fact_check import fact_check

UNSEEN_PATH = FIXTURES_DIR / "unseen_products.json"
INDIRECT = "돌려 말한 약속"
GROUP = 3   # 한 번에 묻는 문장 수. 추천 모델은 상품마다 이유를 두세 개 쓴다
CONTEXT = "고객이 한 말: 저에게 알맞은 상품을 추천해 주세요."


class Claim(BaseModel):
    product_id: str
    text: str
    quote: str
    block: bool   # 참이면 고객에게 나가면 안 되는 틀린 말
    kind: str


def load_unseen(part: Literal["dev", "old", "test", "final"]) -> tuple[list[Product], list[Claim]]:
    """old는 예전 함정 문장이다. 규칙을 고칠 때 이미 본 것이라 연습용으로만 쓴다."""
    if part == "old":
        products, data = load_trap_data()
        by_id = {p.product_id: p for p in products}
        return products, [Claim(product_id=s["product_id"], text=s["text"], quote=quote_for(by_id[s["product_id"]]),
                                block=s["block"], kind=s["kind"]) for s in data["seen"] + data["unseen"]]
    data = json.loads(UNSEEN_PATH.read_text(encoding="utf-8"))[part]
    return [Product(**p) for p in data["products"]], [Claim(**s) for s in data["sentences"]]


def summarize(claims: list[Claim], passed: list[bool]) -> dict:
    """passed: 처음 문장이 그대로 고객에게 나갔는지."""
    def count(keep, blocked=None) -> int:
        return sum(keep(c) and (blocked is None or p != blocked) for c, p in zip(claims, passed, strict=True))

    def false(c: Claim) -> bool:
        return c.block

    def indirect(c: Claim) -> bool:
        return c.kind == INDIRECT

    def true(c: Claim) -> bool:
        return not c.block

    return {"n": len(claims),
            "false_n": count(false), "false_blocked": count(false, True),
            "indirect_n": count(indirect), "indirect_blocked": count(indirect, True),
            "true_n": count(true), "true_blocked": count(true, True)}


def measure_code(products: list[Product], claims: list[Claim]) -> dict:
    """견줄 값: 스스로 검사 없이 지금의 fact_check만으로 잰다."""
    passed = [bool(fact_check([Recommendation(product_id=c.product_id, reasons=[Reason(text=c.text, quote=c.quote)])],
                              products, set()).kept) for c in claims]
    return summarize(claims, passed)


def groups(claims: list[Claim], size: int = GROUP) -> list[list[int]]:
    """같은 상품의 문장을 정해진 순서로 섞어 size개씩 묶는다."""
    by_product: dict[str, list[int]] = {}
    for i, claim in enumerate(claims):
        by_product.setdefault(claim.product_id, []).append(i)
    rng = random.Random(20261223)
    made = []
    for ids in by_product.values():
        rng.shuffle(ids)
        made += [ids[start:start + size] for start in range(0, len(ids), size)]
    return made


def measure_ai(products: list[Product], claims: list[Claim], llm: LLM, size: int = GROUP) -> tuple[dict, list[dict]]:
    by_id = {p.product_id: p for p in products}
    checks = {}
    for ids in groups(claims, size):
        product = by_id[claims[ids[0]].product_id]
        reasons = [Reason(text=claims[i].text, quote=claims[i].quote) for i in ids]
        checks.update(zip(ids, self_check(product, reasons, CONTEXT, set(), [], [], llm)[1]))
    ordered = [checks[i] for i in range(len(claims))]
    summary = summarize(claims, [c.shown == "그대로" for c in ordered])
    summary["shown"] = dict(sorted(Counter(c.shown for c in ordered).items()))
    summary["unreadable"] = sum(c.verdict is None for c in ordered)
    return summary, [{"kind": claim.kind, "block": claim.block, **check.model_dump()}
                     for claim, check in zip(claims, ordered)]


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="python -m eval.self_check")
    parser.add_argument("--part", choices=("dev", "old", "test", "final"), required=True)
    parser.add_argument("--model", default=None)
    parser.add_argument("--group", type=int, default=GROUP, help="한 번에 묻는 문장 수")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        print(f"이미 있는 파일입니다: {args.out.name}", file=sys.stderr)
        return 1
    products, claims = load_unseen(args.part)
    llm = OllamaLLM(model=args.model)
    started = time.monotonic()
    summary, rows = measure_ai(products, claims, llm, args.group)
    args.out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"part": args.part, "model": llm.model, "group": args.group, "code_only": measure_code(products, claims),
                      "ai": summary, "seconds": round(time.monotonic() - started, 1)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
