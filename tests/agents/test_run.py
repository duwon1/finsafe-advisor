import pytest

from agents.flow import DIAGNOSIS_MESSAGE
from agents.run import format_result, main
from core.models import ConsultResult, Exclusion, Reason, Recommendation, RemovedSentence


def test_format_result_shows_every_part(products):
    result = ConsultResult(
        status="추천", customer_id="C-A", question="q",
        exclusions=[Exclusion(product_id="F-008", product_name="가상 누리 코리아성장 증권투자신탁[주식]",
                              reason="상품 위험 2등급, 안정형 허용 범위(6등급) 밖", basis="금융소비자보호법 제17조 제3항")],
        recommendations=[Recommendation(product_id="F-001", reasons=[
            Reason(text="총보수가 낮습니다.", quote="총보수는 연 0.15%이며 환매수수료는 없다")])],
        removed_sentences=[RemovedSentence(product_id="F-001", text="총보수가 연 0.9%입니다.", reason="숫자가 상품 정보와 다름: 0.9")])
    text = format_result(result, products)
    assert "⛔ 제외: 가상 누리 코리아성장 증권투자신탁[주식] (상품 위험 2등급, 안정형 허용 범위(6등급) 밖)" in text
    assert "추천: 가상 한빛 개인 MMF" in text
    assert '근거: "총보수는 연 0.15%이며 환매수수료는 없다"' in text
    assert "✂ 지운 문장: 총보수가 연 0.9%입니다. (숫자가 상품 정보와 다름: 0.9)" in text


def test_format_result_prints_the_quote_on_one_line(products):
    result = ConsultResult(status="추천", customer_id="C-A", question="q", recommendations=[
        Recommendation(product_id="F-001", reasons=[Reason(text="낮습니다.", quote="총보수는  연\n0.15%이며")])])
    assert '근거: "총보수는 연 0.15%이며"' in format_result(result, products)


def test_main_saves_decision_log(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("DECISION_LOG_DIR", str(tmp_path))
    assert main(["--customer", "C-D", "--question", "추천해 주세요"]) == 0
    assert DIAGNOSIS_MESSAGE in capsys.readouterr().out
    assert len(list(tmp_path.glob("*.json"))) == 1


def test_main_catalog_uses_open_retriever_products_and_retriever(tmp_path, monkeypatch, capsys, products):
    monkeypatch.setenv("DECISION_LOG_DIR", str(tmp_path))
    retriever = object()
    seen = {}

    def fake_consult(customer, question, candidates, llm, retriever=None, **kwargs):
        seen.update(candidates=candidates, retriever=retriever)
        return ConsultResult(status="추천", customer_id=customer.customer_id, question=question,
                             log={"customer_id": customer.customer_id, "question": question})

    monkeypatch.setattr("search.build.open_retriever", lambda: (products[:3], retriever))
    monkeypatch.setattr("agents.run.consult", fake_consult)
    assert main(["--customer", "C-A", "--question", "추천해 주세요", "--catalog"]) == 0
    assert seen["candidates"] == products[:3]
    assert seen["retriever"] is retriever


@pytest.mark.parametrize("env,models", [
    ({"OLLAMA_MODEL": "base"}, ("base", "base", "base")),
    ({"OLLAMA_MODEL": "base", "RECOMMEND_MODEL": "tuned"}, ("base", "tuned", "base")),
    ({"OLLAMA_MODEL": "base", "RECOMMEND_MODEL": "", "JUDGE_MODEL": ""}, ("base", "base", "base")),
    ({"OLLAMA_MODEL": "base", "RECOMMEND_MODEL": "tuned", "JUDGE_MODEL": "judge"}, ("base", "tuned", "judge"))])
def test_main_reads_every_model_name(tmp_path, monkeypatch, env, models):
    monkeypatch.setenv("DECISION_LOG_DIR", str(tmp_path))
    monkeypatch.delenv("RECOMMEND_MODEL", raising=False)
    monkeypatch.delenv("JUDGE_MODEL", raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    seen = []

    def fake_consult(customer, question, candidates, llm, retriever=None, recommend_llm=None, judge_llm=None):
        seen.append((llm.model, (recommend_llm or llm).model, judge_llm and judge_llm.model))
        return ConsultResult(status="추천", customer_id=customer.customer_id, question=question,
                             log={"customer_id": customer.customer_id, "question": question})

    monkeypatch.setattr("agents.run.consult", fake_consult)
    assert main(["--customer", "C-A", "--question", "q"]) == 0
    assert seen == [models]
