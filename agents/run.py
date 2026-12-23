"""가상 고객으로 상담을 한 번 돌려 보는 명령: python -m agents.run --customer C-A --demo"""

import argparse
import os
import sys

from agents.flow import consult
from agents.llm import OllamaLLM
from app.decision_log import DecisionLog
from core.fixtures import get_customer, load_products
from core.models import ConsultResult, Product
from search import build


def format_result(result: ConsultResult, products: list[Product]) -> str:
    names = {p.product_id: p.product_name for p in products}
    lines = [f"상태: {result.status}"]
    if result.message:
        lines.append(result.message)
    for e in result.exclusions:
        lines.append(f"⛔ 제외: {e.product_name} ({e.reason})")
    for rec in result.recommendations:
        lines.append(f"추천: {names.get(rec.product_id, rec.product_id)}")
        for reason in rec.reasons:
            lines.append(f"  - {reason.text}")
            lines.append(f'    근거: "{" ".join(reason.quote.split())}"')
    for c in result.self_checks:
        if c.shown == "원문":
            lines.append(f"✎ 스스로 바꿈: {c.before} → {' '.join(c.after.split())} ({c.why})")
    for s in result.removed_sentences:
        lines.append(f"✂ 지운 문장: {s.text} ({s.reason})")
    for d in result.dropped:
        lines.append(f"✂ 뺀 추천: {d.product_id} ({d.reason})")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="python -m agents.run")
    parser.add_argument("--customer", required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--question")
    group.add_argument("--demo", action="store_true")
    parser.add_argument("--catalog", action="store_true")  # 가상 상품 대신 AI Hub 상품과 검색을 쓴다
    args = parser.parse_args(argv)

    customer = get_customer(args.customer)
    if args.catalog:
        products, retriever = build.open_retriever()
    else:
        products, retriever = load_products(), None
    llm = OllamaLLM()
    name = os.environ.get("RECOMMEND_MODEL")
    recommend_llm = OllamaLLM(model=name) if name else None
    judge = os.environ.get("JUDGE_MODEL")   # 있으면 추천 이유를 스스로 검사한다
    judge_llm = OllamaLLM(model=judge) if judge else None
    if args.demo:
        asks = [(d.scenario, d.question) for d in customer.demo_questions]
    else:
        asks = [(None, args.question)]
    for scenario, question in asks:
        if scenario:
            print(f"=== {scenario}: {question}")
        result = consult(customer, question, products, llm, retriever=retriever, recommend_llm=recommend_llm,
                         judge_llm=judge_llm)
        print(format_result(result, products))
        DecisionLog.model_validate(result.log).save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
