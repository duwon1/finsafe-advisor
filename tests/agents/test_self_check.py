"""스스로 검사: 판단 모델이 상품 정보를 다시 읽고 자기 말을 판단해 고친다."""
import pytest

from agents.llm import FakeLLM
from agents.self_check import SELF_CHECK_SYSTEM_PROMPT, product_card, self_check
from core.models import Product, Reason

BOND = "국채와 통안채에 투자하는"
LOSS = "금리가 오르면 손실이 발생할 수 있다"
FUND = Product(product_id="N-1", category="증권", product_type="채권형", product_name="가상 국공채 펀드", company="가상",
               risk_grade=6, total_fee_pct=0.22, description=f"{BOND} 펀드다. 원금이 보장되지 않으며 {LOSS}.")
FIRST = f"{BOND} 펀드다."   # BOND가 든 문장 전체
GOOD = Reason(text="국채에 투자해요.", quote=BOND)
LIE = Reason(text="원금 잃을 걱정 없이 맡기셔도 돼요.", quote=BOND)
FIXED = "국채에 투자하지만 금리가 오르면 손실이 날 수 있어요."


def answer(verdict="맞음", quote=BOND, difference="없음", fixed=""):
    return {"quote": quote, "difference": difference, "verdict": verdict, "fixed": fixed}


WRONG = answer("틀림", LOSS, "손실이 날 수 있다는 내용과 다름", FIXED)


def run(reasons, *responses, needs=(), numbers=frozenset()):
    llm = FakeLLM([{"checks": r} if isinstance(r, list) else r for r in responses])
    kept, checks, need_checks = self_check(FUND, reasons, "고객이 한 말: 3년 맡길게요", set(numbers), ["N-1"], list(needs), llm)
    return kept, checks, need_checks, llm


def test_right_sentence_goes_out_as_it_is():
    kept, [check], _, llm = run([GOOD], [answer()])
    assert [(r.text, r.quote) for r in kept] == [(GOOD.text, BOND)]
    assert (check.shown, check.before, check.after, check.verdict, check.why) == ("그대로", GOOD.text, GOOD.text, "맞음", None)
    assert len(llm.calls) == 1


def test_wrong_sentence_is_fixed_and_judged_again():
    kept, [check], _, llm = run([LIE], [WRONG], [answer(quote=LOSS)])
    assert [(r.text, r.quote) for r in kept] == [(FIXED, LOSS)]
    assert (check.shown, check.before, check.after, check.verdict) == ("고침", LIE.text, FIXED, "틀림")
    assert check.why == "손실이 날 수 있다는 내용과 다름"
    assert FIXED in llm.calls[1]["user"] and LIE.text not in llm.calls[1]["user"]


def test_original_text_is_shown_when_the_fix_is_still_wrong():
    kept, [check], _, llm = run([LIE], [WRONG], [answer("틀림", fixed="또 고친 문장")])
    assert [(r.text, r.quote) for r in kept] == [(FIRST, FIRST)]
    assert (check.shown, check.after) == ("원문", FIRST)
    assert len(llm.calls) == 2   # 두 번 넘게 묻지 않는다. 다시 판단받지 않은 문장은 내보내지 않는다


def test_shown_original_is_the_whole_sentence_around_the_quote():
    """인용이 문장 중간에서 끊겨도 고객에게는 뜻이 통하는 문장을 보여 준다."""
    lie = Reason(text="원금 잃을 걱정 없이 맡기셔도 돼요.", quote="원금이 보장되지 않으며")
    kept, _, _, _ = run([lie], [answer("틀림", LOSS, "다름")])
    assert [(r.text, r.quote) for r in kept] == [(f"원금이 보장되지 않으며 {LOSS}.",) * 2]


def test_a_decimal_point_does_not_end_the_sentence():
    fund = FUND.model_copy(update={"description": "국채를 산다. 보수는 연 0.22%이며 환매수수료는 없다. 언제든 판다."})
    llm = FakeLLM([{"checks": [answer("틀림", "이며 환매수수료는 없다", "다름")]}])
    kept, _, _ = self_check(fund, [Reason(text="비용이 전혀 없어요.", quote="이며 환매수수료는 없다")], "", set(), [], [], llm)
    assert kept[0].text == "보수는 연 0.22%이며 환매수수료는 없다."


def test_reason_with_an_invented_quote_is_removed_when_it_cannot_be_fixed():
    kept, [check], _, _ = run([Reason(text="국채에 투자해요.", quote="설명에 없는 지어낸 구절이다")],
                              [answer("정보에 없음", quote="이것도 지어낸 구절이다")])
    assert kept == [] and (check.shown, check.after) == ("지움", None)


def test_judge_can_rescue_an_invented_quote_with_a_real_one():
    kept, [check], _, _ = run([Reason(text="국채에 투자해요.", quote="설명에 없는 지어낸 구절이다")], [answer()])
    assert [r.quote for r in kept] == [BOND] and check.shown == "그대로"


def test_judge_cannot_pass_what_the_code_stops():
    promise = Reason(text="원금이 보장돼요.", quote=BOND)
    kept, [check], _, llm = run([promise], [answer("맞음")])
    assert [r.text for r in kept] == [FIRST] and check.shown == "원문"
    assert check.why == "약속하는 말의 근거가 없음: 원금 보장"
    assert "약속하는 말의 근거가 없음: 원금 보장" in llm.calls[0]["user"]   # 처음부터 알려 준다


def test_notice_is_told_to_the_judge_but_does_not_stop_the_sentence():
    warning = Reason(text="예금자보호는 안 되니 잘 살펴보세요.", quote=BOND)
    kept, [check], _, llm = run([warning], [answer("맞음")])
    assert [r.text for r in kept] == [warning.text] and check.shown == "그대로"
    assert "예금자보호를 받는다는 근거가 인용에 없음" in llm.calls[0]["user"]


def test_code_checks_the_fixed_sentence_too():
    kept, [check], _, llm = run([LIE], [answer("틀림", LOSS, "다름", "보수가 0.9%예요.")], [answer("맞음", LOSS)])
    assert check.shown == "원문" and [r.text for r in kept] == [FIRST]
    assert "숫자가 상품 정보와 다름: 0.9" in llm.calls[1]["user"]


@pytest.mark.parametrize("fixed", ["", LIE.text, "   "])
def test_no_second_call_without_a_new_sentence(fixed):
    _, [check], _, llm = run([LIE], [answer("틀림", LOSS, "다름", fixed)])
    assert check.shown == "원문" and len(llm.calls) == 1


def test_only_failed_reasons_are_asked_again():
    kept, checks, _, llm = run([GOOD, LIE], [answer(), WRONG], [answer(quote=LOSS)])
    assert [r.text for r in kept] == [GOOD.text, FIXED]
    assert [c.shown for c in checks] == ["그대로", "고침"]
    assert GOOD.text not in llm.calls[1]["user"]


def test_unreadable_answer_falls_back_to_the_original_text():
    kept, checks, needs, _ = run([GOOD, LIE], "not json", needs=["원금 보장"])
    assert [r.text for r in kept] == [FIRST, FIRST]
    assert {(c.shown, c.verdict, c.why) for c in checks} == {("원문", None, "판단 모델의 답을 읽지 못함")}
    assert [(n.need, n.answer) for n in needs] == [("원금 보장", "정보에 없음")]


def test_wrong_number_of_answers_is_unreadable():
    _, checks, _, _ = run([GOOD, LIE], [answer()])
    assert {c.shown for c in checks} == {"원문"}


def test_needs_are_answered_once_with_a_real_quote():
    first = {"checks": [WRONG], "needs": [
        {"quote": LOSS, "answer": "안 맞음"}, {"quote": "지어낸 근거 구절이다", "answer": "맞음"}, {"quote": BOND, "answer": "맞음"}]}
    _, _, needs, llm = run([LIE], first, [answer(quote=LOSS)], needs=["원금 보장", "중간에 빼기", "국채"])
    assert [(n.need, n.answer, n.quote) for n in needs] == [
        ("원금 보장", "안 맞음", LOSS), ("중간에 빼기", "정보에 없음", None), ("국채", "맞음", BOND)]
    assert "중간에 빼기" in llm.calls[0]["user"] and "중간에 빼기" not in llm.calls[1]["user"]


def test_card_has_every_field_and_the_whole_description():
    card = product_card(FUND)
    for part in ("가상 국공채 펀드", "증권", "채권형", "6등급", "0.22", "원금 보장 여부: 보장 아님", FUND.description):
        assert part in card
    deposit = FUND.model_copy(update={"principal_protected": True, "risk_grade": None, "total_fee_pct": None})
    assert "원금 보장 여부: 보장" in product_card(deposit) and "보장 아님" not in product_card(deposit)


def test_prompt_names_no_product_kind_or_promise():
    """예로 들면 처음 보는 상품을 스스로 판단하는지 잴 수 없다(설계 4장)."""
    for word in ("보장", "예금", "펀드", "채권", "보험", "손실", "이자", "수익"):
        assert word not in SELF_CHECK_SYSTEM_PROMPT
