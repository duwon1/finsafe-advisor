"""고객이 이름으로 말한 상품 찾기(agents/find_product.py). 비슷한 이름은 코드가 추리고, 어느 것인지는 모델이 정한다."""
import pytest

from agents.find_product import NEAR, find_product, near_names
from agents.llm import FakeLLM, LLMOutputError
from core.models import Product


def product(number, name):
    return Product(product_id=f"T-{number}", category="증권", product_type="주식형", product_name=name, company="", risk_grade=2, description="설명")


SHELF = [product(1, "가람 새벽 증권자투자신탁(주식) A"), product(2, "가람 새벽 증권자투자신탁(주식) C-e"), product(3, "가람 노을 증권투자신탁[채권]"),
         product(4, "누리 배당 증권투자신탁(주식)"), product(5, "누리 단기채 펀드"), *(product(n, f"다솜 {n}호 펀드") for n in range(6, 16))]


def test_the_nearest_names_come_first_and_one_class_stands_for_a_fund():
    near = near_names("가람새벽 펀드", SHELF)
    assert near[0].product_id == "T-1" and "T-2" not in [p.product_id for p in near] and len(near) == NEAR


def test_the_model_says_which_one_it_is():
    llm = FakeLLM([{"numbers": [1]}])
    assert [p.product_id for p in find_product("가람 새벽", SHELF, llm)] == ["T-1"]
    assert "고객이 말한 이름: 가람 새벽" in llm.calls[0]["user"] and "1. 가람 새벽 증권자투자신탁(주식) A" in llm.calls[0]["user"]


def test_the_exact_name_needs_no_model():
    assert [p.product_id for p in find_product(" 가람 새벽  증권자투자신탁(주식)C-e", SHELF, FakeLLM([]))] == ["T-2"]


def test_several_none_and_impossible_numbers():
    assert len(find_product("누리", SHELF, FakeLLM([{"numbers": [1, 2, 2, 99]}]))) == 2
    assert find_product("한빛 우주 펀드", SHELF, FakeLLM([{"numbers": []}])) == []
    assert find_product("가람", [], FakeLLM([])) == []


def test_an_unreadable_answer_is_not_a_guess():
    with pytest.raises(LLMOutputError):
        find_product("가람 새벽", SHELF, FakeLLM(["not json"]))
