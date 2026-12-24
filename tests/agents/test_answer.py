"""추천한 상품에 대한 질문에 상품 정보로만 답한다. 답도 스스로 검사를 거친다."""
from agents.answer import NOT_CHECKED, NOT_WRITTEN, SOURCE_PREFIX, answer_question
from agents.llm import FakeLLM
from agents.self_check import self_check
from core.models import Reason

FEE = "총보수는 연 0.15%이며 환매수수료는 없다"
LOSS = "투자원금의 손실이 발생할 수 있다"


def ask(product, draft, *checked):
    llm, judge = FakeLLM([draft]), FakeLLM([{"checks": [{"sentence": "s", **c}]} for c in checked])
    return answer_question("중간에 빼면 수수료 있나요?", product, "", llm, judge), llm, judge


def test_checked_answer_with_its_quote(product_by_id):
    got, llm, _ = ask(product_by_id["F-001"], {"found": True, "text": "환매수수료는 없어요.", "quote": FEE},
                      {"quote": FEE, "difference": "없음", "verdict": "맞음"})
    assert (got.text, got.quote) == ("환매수수료는 없어요.", FEE + ".")
    assert product_by_id["F-001"].description in llm.calls[0]["user"]


def test_wrong_answer_is_replaced_by_the_original_text(product_by_id):
    got, _, _ = ask(product_by_id["F-001"], {"found": True, "text": "원금을 잃을 일은 없어요.", "quote": FEE},
                    {"quote": LOSS, "difference": "손실이 날 수 있음", "verdict": "틀림"})
    assert got.text.startswith(SOURCE_PREFIX) and LOSS in got.text
    assert got.check.shown == "원문"


def test_says_so_when_it_is_not_in_the_product_information(product_by_id):
    got, _, judge = ask(product_by_id["F-001"], {"found": False, "text": "", "quote": ""})
    assert (got.text, got.quote, judge.calls) == (NOT_WRITTEN, None, [])


def test_an_answer_that_could_not_be_read_or_checked_is_not_called_missing(product_by_id):
    """읽지 못한 것과 상품 정보에 없는 것은 다르다."""
    assert ask(product_by_id["F-001"], "not json")[0].text == NOT_CHECKED
    llm, judge = FakeLLM([{"found": True, "text": "네, 손실이 날 수 있어요.", "quote": NOT_PROTECTED}]), FakeLLM(["not json"])
    assert answer_question("손실이 날 수 있어요?", product_by_id["F-001"], "", llm, judge).text == NOT_CHECKED


# ---- 답은 근거가 설명 글에 없어도 지우지 않는다 (2026-12-24, 작성자 결정) ----
# 실제 상품에서 "손실이 날 수 있어요?"에 AI는 20번 모두 맞게 답했는데, 근거가 설명 글이 아니라 원금 보장 칸이라 19번이 "적혀 있지 않아요"로 지워졌다.
NOT_PROTECTED = "원금 보장 여부: 보장 아님"


def test_answer_is_kept_when_its_evidence_is_not_in_the_description(product_by_id):
    got, _, judge = ask(product_by_id["F-001"], {"found": True, "text": "네, 손실이 날 수 있어요.", "quote": NOT_PROTECTED},
                        {"quote": NOT_PROTECTED, "difference": "없음", "verdict": "맞음"})
    assert (got.text, got.quote, got.check.shown) == ("네, 손실이 날 수 있어요.", NOT_PROTECTED, "그대로")
    assert "코드가 찾은 문제" not in judge.calls[0]["user"]


def test_a_wrong_answer_is_replaced_by_the_field_the_judge_pointed_at(product_by_id):
    """처음 답이 댄 관계없는 구절로 되돌아가지 않는다."""
    got, _, _ = ask(product_by_id["F-001"], {"found": True, "text": "네, 원금이 보장돼요.", "quote": FEE},
                    {"quote": NOT_PROTECTED, "difference": "보장 아님", "verdict": "틀림"})
    assert (got.text, got.check.shown) == (SOURCE_PREFIX + NOT_PROTECTED, "원문")


def test_judge_still_blocks_a_wrong_answer(product_by_id):
    got, _, _ = ask(product_by_id["F-001"], {"found": True, "text": "언제든 두 배로 드려요.", "quote": NOT_PROTECTED},
                    {"quote": "없는 구절이라 찾을 수 없다", "difference": "없는 내용", "verdict": "정보에 없음"})
    assert got.text == NOT_WRITTEN


def test_numbers_that_are_not_in_the_product_information_are_still_blocked(product_by_id):
    got, _, _ = ask(product_by_id["F-001"], {"found": True, "text": "수수료는 연 7.77%예요.", "quote": FEE},
                    {"quote": FEE, "difference": "없음", "verdict": "맞음"})
    assert got.text == f"{SOURCE_PREFIX}{FEE}."


def test_reasons_for_a_recommendation_still_need_the_description(product_by_id):
    judge = FakeLLM([{"checks": [{"sentence": "s", "quote": NOT_PROTECTED, "difference": "없음", "verdict": "맞음"}]}])
    kept, [check], _ = self_check(product_by_id["F-001"], [Reason(text="원금은 보장되지 않아요.", quote=NOT_PROTECTED)], "", set(), ["F-001"], [], judge)
    assert (kept, check.shown) == ([], "지움")
