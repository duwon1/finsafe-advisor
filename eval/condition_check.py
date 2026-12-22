"""조건 추출이 맞는지, 후보 10개 중 기대 조건에 맞는 상품이 몇 개인지 재는 명령: python -m eval.condition_check"""
import json
import sys
from dataclasses import dataclass

from agents.extractor import extract_conditions
from agents.llm import LLM, LLMOutputError, OllamaLLM
from core.fixtures import FIXTURES_DIR
from core.models import Conditions, Product, RiskType
from rules.suitability import check_suitability
from search.build import open_retriever
from search.shortlist import build_shortlist, match_count

CASES_PATH = FIXTURES_DIR / "condition_questions.json"


@dataclass(frozen=True)
class ConditionCase:
    question: str
    risk_type: RiskType
    product_type: str | None
    risk_preference: str | None
    group: str = "기준"   # 기준, 확인, 까다로움


def load_cases() -> list[ConditionCase]:
    rows = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    return [ConditionCase(**row) for row in rows]


def _ratio(num: float, den: int) -> float:
    return round(num / den, 4) if den else 0.0


def measure_cases(cases: list[ConditionCase], products: list[Product], retriever, llm: LLM,
                  k: int = 10) -> dict:
    type_ok = preference_ok = both_ok = 0
    before_total = after_total = with_expected = 0
    for case in cases:
        try:
            extracted = extract_conditions(case.question, llm)
            right_type = extracted.product_type == case.product_type
            right_preference = extracted.risk_preference == case.risk_preference
        except LLMOutputError:
            extracted = Conditions()
            right_type = right_preference = False
        type_ok += right_type
        preference_ok += right_preference
        both_ok += right_type and right_preference

        expected = Conditions(product_type=case.product_type, risk_preference=case.risk_preference)
        needed = (case.product_type is not None) + (case.risk_preference is not None)
        if not needed:
            continue
        allowed = check_suitability(case.risk_type, products).allowed
        ranked = retriever.top_k(case.question, allowed, len(allowed))
        before = retriever.top_k(case.question, allowed, k)
        after = build_shortlist(ranked, extracted, case.risk_type, k)
        with_expected += 1
        before_total += sum(match_count(p, expected, case.risk_type) == needed for p in before)
        after_total += sum(match_count(p, expected, case.risk_type) == needed for p in after)

    n = len(cases)
    return {
        "cases": n,
        "type_correct": _ratio(type_ok, n),
        "preference_correct": _ratio(preference_ok, n),
        "both_correct": _ratio(both_ok, n),
        "matched_before": _ratio(before_total, with_expected),
        "matched_after": _ratio(after_total, with_expected),
    }


def main(argv: list[str] | None = None) -> int:
    products, retriever = open_retriever()
    llm = OllamaLLM()
    groups: dict[str, list[ConditionCase]] = {}
    for case in load_cases():
        groups.setdefault(case.group, []).append(case)
    print(json.dumps({group: measure_cases(cases, products, retriever, llm) for group, cases in groups.items()},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
