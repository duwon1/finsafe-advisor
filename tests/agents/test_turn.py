from agents.llm import FakeLLM
from agents.turn import Turn, read_turn


def test_prompt_has_the_last_question_and_the_shown_products():
    llm = FakeLLM([{"kind": "고름", "product_number": 2}])
    got = read_turn("두 번째 걸로요", "이 상품을 권해요.", ["가상 A", "가상 B"], llm)
    assert got == Turn(kind="고름", product_number=2)
    prompt = llm.calls[0]["user"]
    assert "이 상품을 권해요." in prompt and "1. 가상 A" in prompt and "2. 가상 B" in prompt and "두 번째 걸로요" in prompt


def test_number_outside_the_list_is_dropped():
    assert read_turn("5번이요", "", ["가상 A"], FakeLLM([{"kind": "고름", "product_number": 5}])).product_number is None
    assert read_turn("0번이요", "", ["가상 A"], FakeLLM([{"kind": "고름", "product_number": 0}])).product_number is None


def test_unreadable_answer_is_read_as_a_wish():
    """못 알아들어도 대화는 이어진다. 원하는 것으로 보고 조건을 읽는 쪽이 가장 안전하다."""
    assert read_turn("음", "", [], FakeLLM(["not json"])) == Turn(kind="원하는 것", product_number=None)


def test_a_product_asked_by_name_is_carried_over():
    llm = FakeLLM([{"kind": "상품 질문", "product_number": None, "product_name": " 가상 C "}, {"kind": "상품 질문"}])
    assert read_turn("가상 C는 만기가 언제예요?", "", ["가상 A"], llm).product_name == "가상 C"
    assert read_turn("수수료는요?", "", ["가상 A"], llm, other="가상 C").product_name == ""
    assert "바로 앞에서 물은 다른 상품" not in llm.calls[0]["user"] and "바로 앞에서 물은 다른 상품: 가상 C" in llm.calls[1]["user"]
