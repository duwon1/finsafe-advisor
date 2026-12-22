import json

import pytest

import eval.retrieval_recall as rr
from agents.llm import FakeLLM
from core.models import Product
from eval.labels import Label
from eval.retrieval_recall import main, measure
from search.embedder import FakeEmbedder
from search.index import Retriever, build_index


def product(pid, name, grade, description, product_type="채권형"):
    return Product(product_id=pid, category="증권", product_type=product_type, product_name=name,
                   company="", risk_grade=grade, description=description)


PRODUCTS = [
    product("P1", "가짜 채권 펀드", 5, "채권 채권"),
    product("P2", "가짜 주식 펀드", 2, "주식 주식", "주식형"),
    product("P3", "같은 이름 펀드", 5, "채권"),
    product("P4", "같은 이름 펀드", 5, "예금"),
]
EMBEDDER = FakeEmbedder(["채권", "주식"])
RETRIEVER = Retriever(build_index(PRODUCTS, EMBEDDER), EMBEDDER)

LABELS = [
    Label(question="안정추구형입니다. 채권 상품 추천", risk_type="안정추구형", gold_names=["가짜 채권 펀드", "같은  이름 펀드", "없는 상품"]),
    Label(question="안정추구형입니다. 주식 상품 추천", risk_type="안정추구형", gold_names=["가짜 주식 펀드"]),
    Label(question="성향 없음", risk_type=None, gold_names=["가짜 채권 펀드"]),
]


def test_measure_counts():
    m = measure(LABELS, PRODUCTS, RETRIEVER, ks=[1, 3])
    assert (m["questions"], m["skipped_no_risk"]) == (2, 1)
    assert (m["gold_total"], m["gold_unlinked"], m["gold_unsuitable"]) == (4, 1, 1)
    assert m["recall@1"] == 0.3333      # 이어진 정답 3개 중 P1 하나
    assert m["recall_suitable@1"] == 0.5
    assert m["recall@3"] == 0.6667      # P1, 그리고 이름이 같은 P3·P4 중 하나
    assert m["recall_suitable@3"] == 1.0
    assert (m["hit@1"], m["hit@3"]) == (0.5, 0.5)
    assert m["mean_search_ms"] >= 0


def test_main_prints_one_json_without_text(monkeypatch, capsys):
    monkeypatch.setattr(rr, "open_retriever", lambda: (PRODUCTS, RETRIEVER))
    monkeypatch.setattr(rr, "aihub_data_dir", lambda: "unused")
    monkeypatch.setattr(rr, "load_labels", lambda data_dir, split: LABELS)
    assert main(["--split", "Validation", "--k", "1"]) == 0
    out = capsys.readouterr().out
    assert "recall@1" in json.loads(out)
    assert "채권 상품 추천" not in out and "펀드" not in out


def test_non_positive_k_or_limit_exits_before_loading(monkeypatch):
    def boom(*args):
        raise AssertionError("데이터를 읽으면 안 된다")

    monkeypatch.setattr(rr, "aihub_data_dir", boom)
    for argv in (["--k", "0"], ["--k", "10", "-1"], ["--limit", "0"]):
        with pytest.raises(SystemExit) as exc:
            main(argv)
        assert exc.value.code == 2


def test_measure_with_llm_puts_matching_gold_first():
    products = [
        product("B1", "가짜 첫째 펀드", 5, "채권 채권 채권"),
        product("S1", "가짜 둘째 펀드", 2, "주식 주식", "주식형"),
    ]
    embedder = FakeEmbedder(["채권", "주식"])
    retriever = Retriever(build_index(products, embedder), embedder)
    labels = [
        Label(question="채권 채권 주식 상품", risk_type="공격투자형", gold_names=["가짜 둘째 펀드"]),
        Label(question="성향 없음", risk_type=None, gold_names=["가짜 둘째 펀드"]),
    ]
    plain = measure(labels, products, retriever, ks=[1])
    fixed = measure(labels, products, retriever, ks=[1], llm=FakeLLM([{"product_type": "주식형"}]))
    assert plain["recall@1"] == 0.0
    assert fixed["recall@1"] == 1.0


def test_measure_with_llm_error_falls_back_to_plain_order():
    labels = [Label(question="채권 상품", risk_type="안정추구형", gold_names=["가짜 채권 펀드"])]
    m = measure(labels, PRODUCTS, RETRIEVER, ks=[1], llm=FakeLLM(["json 아님"]))
    assert m["recall@1"] == 1.0


def test_main_with_conditions_uses_ollama_llm(monkeypatch, capsys):
    monkeypatch.setattr(rr, "open_retriever", lambda: (PRODUCTS, RETRIEVER))
    monkeypatch.setattr(rr, "aihub_data_dir", lambda: "unused")
    monkeypatch.setattr(rr, "load_labels", lambda data_dir, split: LABELS[:1])
    monkeypatch.setattr(rr, "OllamaLLM", lambda: FakeLLM([{}]))
    assert main(["--k", "1", "--with-conditions"]) == 0
    assert "recall@1" in json.loads(capsys.readouterr().out)
