import pytest
from pydantic import ValidationError

from agents.llm import FakeLLM
from agents.recommender import (
    RECOMMEND_SYSTEM_PROMPT,
    RecommenderOutput,
    build_recommend_prompt,
    recommend,
)
from core.models import Conditions


def rec(pid):
    return {"product_id": pid, "reasons": [{"text": "좋습니다.", "quote": "언제든 환매할 수 있다"}]}


def test_prompt_lists_only_given_products(customer_by_id, product_by_id):
    prompt = build_recommend_prompt(customer_by_id["C-A"], "안전하게 굴리고 싶어요",
                                    Conditions(period_months=36),
                                    [product_by_id["F-001"], product_by_id["F-002"]])
    assert "F-001" in prompt and product_by_id["F-001"].description in prompt
    assert "F-008" not in prompt
    assert "안정형" in prompt and "언급 없음" in prompt


def test_prompt_cuts_long_description(customer_by_id, product_by_id):
    p = product_by_id["F-001"].model_copy(update={"description": "가" * 2000 + "나"})
    prompt = build_recommend_prompt(customer_by_id["C-A"], "질문", None, [p])
    assert "가" * 2000 in prompt and "나" not in prompt.split("설명: ")[1]
    assert p.description.endswith("나")     # 원본 상품은 그대로


def test_prompt_without_conditions(customer_by_id, product_by_id):
    prompt = build_recommend_prompt(customer_by_id["C-A"], "질문", None, [product_by_id["F-012"]])
    assert "해당 없음" in prompt and "언급 없음" not in prompt


def test_recommend_dedupes_and_caps_at_four(customer_by_id, products):
    llm = FakeLLM([{"recommendations": [rec(p) for p in ["F-001", "F-001", "F-002", "F-003", "F-004", "F-005"]]}])
    result = recommend(customer_by_id["C-C"], "질문", Conditions(), products, llm)
    assert [r.product_id for r in result] == ["F-001", "F-002", "F-003", "F-004"]
    assert llm.calls[0]["system"] == RECOMMEND_SYSTEM_PROMPT
    assert llm.calls[0]["schema"] is RecommenderOutput


def test_recommend_without_products_skips_llm(customer_by_id):
    llm = FakeLLM([])
    assert recommend(customer_by_id["C-A"], "질문", Conditions(), [], llm) == []
    assert llm.calls == []


def test_recommendation_requires_at_least_one_reason():
    with pytest.raises(ValidationError):
        RecommenderOutput.model_validate({"recommendations": [{"product_id": "F-001", "reasons": []}]})
    schema = RecommenderOutput.model_json_schema()
    assert schema["$defs"]["Recommendation"]["properties"]["reasons"]["minItems"] == 1
