import json
from collections import Counter

import eval.condition_check as cc
from agents.llm import FakeLLM
from core.models import Product
from eval.condition_check import ConditionCase, load_cases, main, measure_cases
from search.embedder import FakeEmbedder
from search.index import Retriever, build_index


def product(pid, name, grade, description, product_type):
    return Product(product_id=pid, category="증권", product_type=product_type, product_name=name,
                   company="", risk_grade=grade, description=description)


PRODUCTS = [
    product("B1", "가짜 첫째 펀드", 5, "채권 채권 채권", "채권형"),
    product("B2", "가짜 둘째 펀드", 5, "채권 채권", "채권형"),
    product("S1", "가짜 셋째 펀드", 2, "주식 주식", "주식형"),
    product("S2", "가짜 넷째 펀드", 2, "주식", "주식형"),
]
EMBEDDER = FakeEmbedder(["채권", "주식"])
RETRIEVER = Retriever(build_index(PRODUCTS, EMBEDDER), EMBEDDER)


def test_load_cases_has_three_groups():
    cases = load_cases()
    assert Counter(c.group for c in cases) == {"기준": 20, "확인": 10, "까다로움": 6}
    assert len({c.question for c in cases}) == 36


def test_load_cases_has_twenty_with_expected_mix():
    cases = [c for c in load_cases() if c.group == "기준"]
    assert len(cases) == 20
    kinds = Counter((c.product_type is not None, c.risk_preference is not None) for c in cases)
    assert kinds == {(False, False): 4, (True, False): 6, (False, True): 5, (True, True): 5}
    assert all(c.risk_type for c in cases)


def test_measure_cases_counts_by_hand():
    cases = [
        ConditionCase("채권 채권 주식 상품", "공격투자형", "주식형", None),
        ConditionCase("채권 상품", "공격투자형", "채권형", "낮게"),
    ]
    llm = FakeLLM([{"product_type": "주식형"}, {"product_type": "채권형"}])
    m = measure_cases(cases, PRODUCTS, RETRIEVER, llm, k=2)
    assert m["cases"] == 2
    assert (m["type_correct"], m["preference_correct"], m["both_correct"]) == (1.0, 0.5, 0.5)
    # 문항1: 고치기 전 B1·B2(0개) → 후 S1·S2(2개). 문항2: 전후 모두 B1·B2(둘 다 맞음 2개)
    assert m["matched_before"] == 1.0
    assert m["matched_after"] == 2.0
    assert len(llm.calls) == 2


def test_cases_without_expected_conditions_are_left_out_of_matched_mean():
    cases = [
        ConditionCase("채권 채권 주식 상품", "공격투자형", "주식형", None),
        ConditionCase("아무 말", "공격투자형", None, None),
    ]
    llm = FakeLLM([{"product_type": "주식형"}, {}])
    m = measure_cases(cases, PRODUCTS, RETRIEVER, llm, k=2)
    assert m["both_correct"] == 1.0
    assert (m["matched_before"], m["matched_after"]) == (0.0, 2.0)


def test_extraction_error_counts_wrong_and_shortlist_is_unchanged():
    cases = [ConditionCase("채권 채권 주식 상품", "공격투자형", "주식형", None)]
    m = measure_cases(cases, PRODUCTS, RETRIEVER, FakeLLM(["json 아님"]), k=2)
    assert (m["type_correct"], m["preference_correct"], m["both_correct"]) == (0.0, 0.0, 0.0)
    assert m["matched_before"] == m["matched_after"] == 0.0


def test_main_prints_one_json_without_text(monkeypatch, capsys):
    cases = [ConditionCase("채권 상품 질문입니다", "공격투자형", "채권형", None)]
    monkeypatch.setattr(cc, "open_retriever", lambda: (PRODUCTS, RETRIEVER))
    monkeypatch.setattr(cc, "OllamaLLM", lambda: FakeLLM([{"product_type": "채권형"}]))
    monkeypatch.setattr(cc, "load_cases", lambda: cases)
    assert main([]) == 0
    out = capsys.readouterr().out
    assert json.loads(out)["기준"]["cases"] == 1
    assert "질문" not in out and "펀드" not in out
    assert out.count("\n") == 1


def test_main_measures_each_group_separately(monkeypatch, capsys):
    cases = [ConditionCase("채권 상품", "공격투자형", "채권형", None, "기준"),
             ConditionCase("주식 상품", "공격투자형", "주식형", None, "확인"),
             ConditionCase("채권 말고 주식", "공격투자형", "주식형", None, "까다로움"),
             ConditionCase("주식 상품 하나", "공격투자형", "주식형", None, "확인")]
    answers = {"채권 상품": "채권형", "주식 상품": "주식형", "채권 말고 주식": "채권형", "주식 상품 하나": "주식형"}

    class ByQuestion:
        def chat_json(self, system, user, schema):
            return schema(product_type=answers[user.removeprefix("고객 질문: ")])

    monkeypatch.setattr(cc, "open_retriever", lambda: (PRODUCTS, RETRIEVER))
    monkeypatch.setattr(cc, "OllamaLLM", ByQuestion)
    monkeypatch.setattr(cc, "load_cases", lambda: cases)
    assert main([]) == 0
    out = json.loads(capsys.readouterr().out)
    assert list(out) == ["기준", "확인", "까다로움"]
    assert [m["cases"] for m in out.values()] == [1, 2, 1]
    assert [m["both_correct"] for m in out.values()] == [1.0, 1.0, 0.0]
    assert out["확인"] == measure_cases([cases[1], cases[3]], PRODUCTS, RETRIEVER, ByQuestion())
