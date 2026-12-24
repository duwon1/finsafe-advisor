"""스스로 검사: 판단 모델이 상품 정보를 다시 읽고 자기 말을 판단해 고친다."""
import pytest

from agents.llm import FakeLLM
from agents.self_check import SELF_CHECK_SYSTEM_PROMPT, product_card, self_check
from core.models import Product, Reason

BOND = "국채와 통안채에 투자하는"
LOSS = "원금이 보장되지 않으며 금리가 오르면 손실이 발생할 수 있다"
FUND = Product(product_id="N-1", category="증권", product_type="채권형", product_name="가상 국공채 펀드", company="가상",
               risk_grade=6, total_fee_pct=0.22, description=f"{BOND} 펀드다. {LOSS}.")
FIRST, SECOND = f"{BOND} 펀드다.", f"{LOSS}."   # 구절에서 마침표까지
GOOD = Reason(text="국채에 투자해요.", quote=BOND)
LIE = Reason(text="원금 잃을 걱정 없이 맡기셔도 돼요.", quote=BOND)
FAKE = "설명에 없는 지어낸 구절이다"


def answer(verdict="맞음", quote=BOND, difference="없음"):
    return {"sentence": "검사한 문장", "quote": quote, "difference": difference, "verdict": verdict}


WRONG = answer("틀림", LOSS, "손실이 날 수 있다는 내용과 다름")


def run(reasons, response, needs=(), product=FUND):
    llm = FakeLLM([{"checks": response} if isinstance(response, list) else response])
    kept, checks, need_checks = self_check(product, reasons, "고객이 한 말: 3년 맡길게요", set(), ["N-1"], list(needs), llm)
    assert len(llm.calls) == 1   # 상품마다 한 번만 묻는다
    return kept, checks, need_checks, llm.calls[0]["user"]


def test_right_sentence_goes_out_as_it_is():
    kept, [check], _, _ = run([GOOD], [answer()])
    assert [(r.text, r.quote) for r in kept] == [(GOOD.text, FIRST)]
    assert (check.shown, check.before, check.after, check.verdict, check.why) == ("그대로", GOOD.text, GOOD.text, "맞음", None)


@pytest.mark.parametrize("verdict", ["틀림", "정보에 없음"])
def test_wrong_sentence_is_replaced_by_the_passage_the_judge_found(verdict):
    """새 문장을 지어 쓰지 않는다. 고쳐 쓴 문장은 첫 시험에서 21개 중 5개가 틀렸다."""
    kept, [check], _, _ = run([LIE], [answer(verdict, LOSS, "손실이 날 수 있다는 내용과 다름")])
    assert [(r.text, r.quote) for r in kept] == [(SECOND, SECOND)]
    assert (check.shown, check.before, check.after, check.verdict) == ("원문", LIE.text, SECOND, verdict)
    assert check.why == "손실이 날 수 있다는 내용과 다름"


def test_own_quote_is_used_when_the_judge_invents_one():
    kept, [check], _, _ = run([LIE], [answer("틀림", FAKE, "다름")])
    assert [r.text for r in kept] == [FIRST] and check.shown == "원문"


def test_reason_without_any_real_quote_is_removed():
    kept, [check], _, _ = run([Reason(text="국채에 투자해요.", quote=FAKE)], [answer("맞음", "이것도 지어낸 구절이다")])
    assert kept == [] and (check.shown, check.after, check.why) == ("지움", None, "인용이 상품 정보에 없음")


def test_judge_can_rescue_an_invented_quote_with_a_real_one():
    kept, [check], _, _ = run([Reason(text="국채에 투자해요.", quote=FAKE)], [answer()])
    assert [r.quote for r in kept] == [FIRST] and check.shown == "그대로"


def test_judge_cannot_pass_what_the_code_stops():
    """값이 정해진 것만 코드가 막는다: 숫자가 상품 정보에 있는가."""
    wrong = Reason(text="보수가 연 0.9%예요.", quote=BOND)
    kept, [check], _, prompt = run([wrong], [answer("맞음")])
    assert [r.text for r in kept] == [FIRST] and check.shown == "원문"
    assert check.why == "숫자가 상품 정보와 다름: 0.9"
    assert "코드가 찾은 문제: 숫자가 상품 정보와 다름: 0.9" in prompt   # 판단하기 전에 알려 준다


@pytest.mark.parametrize("text", ["원금이 보장돼요.", "예금자보호는 안 되니 잘 살펴보세요.", "무조건 이득이에요."])
def test_only_the_judge_decides_what_a_sentence_means(text):
    """낱말 규칙은 맞는 말도 막았다. 뜻은 판단 모델이 가린다(2026-12-24, 작성자 결정)."""
    said = Reason(text=text, quote=BOND)
    kept, _, _, prompt = run([said], [answer("맞음")])
    assert [r.text for r in kept] == [text] and "코드가 찾은 문제" not in prompt
    assert [r.text for r in run([said], [WRONG])[0]] == [SECOND]


def test_a_passage_is_never_shown_without_the_end_of_its_sentence():
    """한국어는 부정이 문장 끝에 온다. "보호되지만"에서 끊긴 원문이 고객에게 나갔다(2026-12-24)."""
    dollar = FUND.model_copy(update={"description": "원금과 이자를 1억 원 한도로 보호되지만 환율 변동으로 인한 손실은 보호되지 않습니다. 언제든 찾을 수 있다."})
    cut = "원금과 이자를 1억 원 한도로 보호되지만"
    whole = "원금과 이자를 1억 원 한도로 보호되지만 환율 변동으로 인한 손실은 보호되지 않습니다."
    said = Reason(text="언제나 안전해요.", quote=cut)
    for response in ([answer("틀림", cut, "다름")], [answer("맞음", cut)], "not json"):
        kept, [check], _, _ = run([said], response, product=dollar)
        assert check.quote == whole and kept[0].quote == whole


def test_same_passage_is_shown_once():
    kept, checks, _, _ = run([LIE, Reason(text="손해 볼 일이 없어요.", quote=BOND)], [WRONG, WRONG])
    assert [r.text for r in kept] == [SECOND] and [c.shown for c in checks] == ["원문", "원문"]


def test_unreadable_answer_falls_back_to_the_original_text():
    kept, checks, needs, _ = run([GOOD, LIE], "not json", needs=["원금 보장"])
    assert [r.text for r in kept] == [FIRST]
    assert {(c.shown, c.verdict, c.why) for c in checks} == {("원문", None, "판단 모델의 답을 읽지 못함")}
    assert [(n.need, n.answer) for n in needs] == [("원금 보장", "정보에 없음")]


def test_judge_copies_the_sentence_before_judging_it():
    """세 문장을 한 번에 물으니 답이 서로 바뀌었다. 무엇을 판단하는지 먼저 쓰게 한다."""
    llm = FakeLLM([{"checks": [answer()]}])
    self_check(FUND, [GOOD], "", set(), [], [], llm)
    [schema] = [d for name, d in llm.calls[0]["schema"].model_json_schema()["$defs"].items() if "Reason" in name]
    assert list(schema["properties"]) == ["sentence", "quote", "difference", "verdict"]


def test_wrong_number_of_answers_is_unreadable():
    _, checks, _, _ = run([GOOD, LIE], [answer()])
    assert {c.shown for c in checks} == {"원문"}


def test_needs_are_answered_with_a_real_quote():
    _, _, needs, prompt = run([LIE], {"checks": [WRONG], "needs": [
        {"quote": LOSS, "answer": "안 맞음"}, {"quote": FAKE, "answer": "맞음"}, {"quote": BOND, "answer": "맞음"}]},
        needs=["원금 보장", "중간에 빼기", "국채"])
    assert [(n.need, n.answer, n.quote) for n in needs] == [
        ("원금 보장", "안 맞음", SECOND), ("중간에 빼기", "정보에 없음", None), ("국채", "맞음", FIRST)]
    assert "중간에 빼기" in prompt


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


def test_need_may_be_grounded_on_a_field_of_the_product_card():
    """상품 정보의 "원금 보장 여부" 칸도 사실이다. 다만 칸 전체를 그대로 베낀 것만 믿는다."""
    deposit = FUND.model_copy(update={"principal_protected": True})
    given = lambda quote: {"checks": [WRONG], "needs": [{"quote": quote, "answer": "맞음"}]}  # noqa: E731
    met = run([LIE], given("원금 보장 여부: 보장"), needs=["원금 보장"], product=deposit)[2][0]
    assert (met.answer, met.quote) == ("맞음", "원금 보장 여부: 보장")
    cut = run([LIE], given("원금 보장 여부: 보장"), needs=["원금 보장"])[2][0]   # 이 상품의 칸은 "보장 아님"이다
    assert (cut.answer, cut.quote) == ("정보에 없음", None)
