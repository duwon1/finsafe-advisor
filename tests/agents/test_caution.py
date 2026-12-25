"""상품마다 늘 보여 주는 주의할 점(agents/caution.py). AI가 설명에서 고르고, 코드는 설명에 있는 글자인지만 본다."""
from agents.caution import NOT_PROTECTED, READ_THE_DOCUMENT, find_cautions
from agents.llm import FakeLLM
from core.models import Product

FUND = Product(product_id="X-1", category="증권", product_type="채권형", product_name="가상 줄바꿈 펀드", company="", risk_grade=5,
               description="국채에 투자한다. 투자원금의 손\n실이 발생할 수 있습니다. 90일 안에 환매하면 이익금의 70%를 낸다.")
LOSS, EARLY = "투자원금의 손실이 발생할 수 있습니다.", "90일 안에 환매하면 이익금의 70%를 낸다."


def found(lose_money="", leave_early="", product=FUND):
    return find_cautions(product, FakeLLM([{"lose_money": lose_money, "leave_early": leave_early, "not_protected": "", "can_change": ""}]))


def pick(*args, **kwargs):
    return found(*args, **kwargs).lines


def test_sentences_the_model_picked_are_shown_after_the_fixed_one():
    assert pick(LOSS, EARLY) == [NOT_PROTECTED, LOSS, EARLY]


def test_what_could_not_be_confirmed_is_said_out_loud():
    """지어낸 문장은 보여 주지 않되, 빠졌다는 것을 숨기지 않는다. 주의할 점이 없는 것과 읽지 못한 것은 다르다."""
    assert pick("원금의 절반을 잃을 수 있습니다.", EARLY) == [NOT_PROTECTED, EARLY, READ_THE_DOCUMENT]
    assert pick(FUND.description * 3) == [NOT_PROTECTED, READ_THE_DOCUMENT]


def test_a_short_caution_is_kept():
    short = FUND.model_copy(update={"description": "암 진단금을 준다. 환급금이 없다."})
    assert pick("환급금이 없다.", product=short) == [NOT_PROTECTED, "환급금이 없다."]


def test_a_sentence_that_fits_two_fields_is_shown_once():
    assert pick(EARLY, EARLY.replace(" ", "")) == [NOT_PROTECTED, EARLY]


def test_the_fixed_sentence_comes_from_the_field_not_from_the_words():
    """원금 보장 칸이 "보장 아님"이면 AI가 아무것도 고르지 않거나 답을 못 읽어도 나온다."""
    assert pick() == [NOT_PROTECTED]
    assert find_cautions(FUND, FakeLLM(["not json"])).lines == [NOT_PROTECTED, READ_THE_DOCUMENT]
    assert pick(product=FUND.model_copy(update={"principal_protected": True})) == []


def test_the_model_reads_the_whole_description():
    llm = FakeLLM(["{}"]); find_cautions(FUND, llm)
    assert FUND.description in llm.calls[0]["user"]


def test_the_loss_sentence_is_kept_apart_for_the_question_before_choosing():
    """이해 확인 질문의 정답은 이 문장에서 나온다. 설명에 없는 문장이면 없는 것으로 친다."""
    assert found(LOSS, EARLY).loss == LOSS and found("", EARLY).loss is None and found("원금의 절반을 잃을 수 있습니다.").loss is None
    assert find_cautions(FUND, FakeLLM(["not json"])).loss is None
