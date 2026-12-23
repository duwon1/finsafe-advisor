"""추천한 상품에 대한 질문에 상품 정보로만 답한다. 답도 스스로 검사를 거친다."""
from agents.answer import NOT_WRITTEN, SOURCE_PREFIX, answer_question
from agents.llm import FakeLLM

FEE = "총보수는 연 0.15%이며 환매수수료는 없다"
LOSS = "투자원금의 손실이 발생할 수 있다"


def ask(product, draft, *checked):
    llm, judge = FakeLLM([draft]), FakeLLM([{"checks": [{"sentence": "s", **c}]} for c in checked])
    return answer_question("중간에 빼면 수수료 있나요?", product, "", llm, judge), llm, judge


def test_checked_answer_with_its_quote(product_by_id):
    got, llm, _ = ask(product_by_id["F-001"], {"found": True, "text": "환매수수료는 없어요.", "quote": FEE},
                      {"quote": FEE, "difference": "없음", "verdict": "맞음"})
    assert (got.text, got.quote) == ("환매수수료는 없어요.", FEE)
    assert product_by_id["F-001"].description in llm.calls[0]["user"]


def test_wrong_answer_is_replaced_by_the_original_text(product_by_id):
    got, _, _ = ask(product_by_id["F-001"], {"found": True, "text": "원금을 잃을 일은 없어요.", "quote": FEE},
                    {"quote": LOSS, "difference": "손실이 날 수 있음", "verdict": "틀림"})
    assert got.text.startswith(SOURCE_PREFIX) and LOSS in got.text
    assert got.check.shown == "원문"


def test_says_so_when_it_is_not_in_the_product_information(product_by_id):
    got, _, judge = ask(product_by_id["F-001"], {"found": False, "text": "", "quote": ""})
    assert (got.text, got.quote, judge.calls) == (NOT_WRITTEN, None, [])


def test_answer_without_a_real_quote_is_not_shown(product_by_id):
    fake = "설명에 없는 지어낸 구절이다"
    got, _, _ = ask(product_by_id["F-001"], {"found": True, "text": "언제든 두 배로 드려요.", "quote": fake},
                    {"quote": fake, "difference": "없음", "verdict": "맞음"})
    assert got.text == NOT_WRITTEN


def test_unreadable_draft_is_not_written(product_by_id):
    assert ask(product_by_id["F-001"], "not json")[0].text == NOT_WRITTEN
