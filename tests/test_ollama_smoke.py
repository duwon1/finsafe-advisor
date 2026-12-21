import pytest

from agents.flow import consult
from agents.llm import OllamaLLM
from core.fixtures import get_customer, load_products


@pytest.mark.ollama
def test_real_ollama_consultation_for_customer_a():
    customer = get_customer("C-A")
    result = consult(customer, customer.demo_questions[0].question, load_products(), OllamaLLM())
    assert result.status in {"추천", "추천 없음"}
    assert {r.product_id for r in result.recommendations} <= {"F-001", "F-002", "F-012"}
