import json

import pytest

from agents.llm import FakeLLM
from agents.recommender import DESCRIPTION_LIMIT, RECOMMEND_SYSTEM_PROMPT, RecommenderOutput
from core.models import Conditions, Product, Reason, Recommendation
from eval.exam import ExamItem
from eval.score import score_item
from finetune.sft import (
    ANSWER_END,
    SftExample,
    exam_user_prompt,
    format_answer,
    reason_key,
    reason_problem,
    render_prompt,
)

# ---- 프롬프트 ----


def test_render_prompt_is_exact():
    assert render_prompt("지시", "질문") == (
        "<|im_start|>system\n지시<|im_end|>\n"
        "<|im_start|>user\n질문<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert ANSWER_END == "<|im_end|>"


def test_render_prompt_does_not_trim():
    assert render_prompt(" 지시\n", "\n질문 \n\n") == (
        "<|im_start|>system\n 지시\n<|im_end|>\n"
        "<|im_start|>user\n\n질문 \n\n<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n")


def graded(grade: int) -> Product:
    return Product(product_id=f"S-{grade}", category="증권", product_type="주식형", product_name=f"가상 {grade}호",
                   company="", risk_grade=grade, description=f"{grade}등급 상품의 설명입니다. \n" * 200)


GRADED = {p.product_id: p for p in map(graded, range(1, 7))}


@pytest.mark.parametrize("risk_type,shown", [
    ("적극투자형", ["S-5", "S-2", "S-6"]),
    ("공격투자형", ["S-5", "S-1", "S-2", "S-6"])])
@pytest.mark.parametrize("conditions", [
    Conditions(),
    Conditions(purpose="노후 준비", period_months=36, amount_won=5_000_000, product_type="주식형",
               risk_preference="높게")])
def test_prompt_equals_what_the_scorer_sends(risk_type, shown, conditions):
    item = ExamItem(item_id="i1", question=" 3년 굴릴 \"공격적인\" 상품\n알려줘 ", risk_type=risk_type,
                    gold_ids=["S-2"], candidate_ids=["S-5", "S-1", "S-2", "S-6"], unsuitable_ids=[])
    llm = FakeLLM([{"recommendations": []}])
    score_item(item, conditions, GRADED, llm, set())
    prompt = exam_user_prompt(item, conditions, GRADED)
    assert llm.calls[0]["system"] == RECOMMEND_SYSTEM_PROMPT
    assert llm.calls[0]["user"] == prompt
    assert [line[len("- 상품 ID: "):] for line in prompt.splitlines() if line.startswith("- 상품 ID: ")] == shown


# ---- 정답 ----


def test_format_answer_is_exact():
    recommendations = [
        Recommendation(product_id="F-003", reasons=[Reason(text="첫 이유", quote="첫 인용"),
                                                    Reason(text="둘째 이유", quote="둘째 인용")]),
        Recommendation(product_id="F-001", reasons=[Reason(text="셋째 이유", quote="셋째 인용")])]
    assert format_answer(recommendations) == """{
  "recommendations": [
    {
      "product_id": "F-003",
      "reasons": [
        {"text": "첫 이유", "quote": "첫 인용"},
        {"text": "둘째 이유", "quote": "둘째 인용"}
      ]
    },
    {
      "product_id": "F-001",
      "reasons": [
        {"text": "셋째 이유", "quote": "셋째 인용"}
      ]
    }
  ]
}"""


def test_format_answer_survives_quotes_newlines_and_backslashes():
    hard = "그는 \"안전\"하다고\n말했다\t\\ {중괄호} 끝\u2028"
    recommendations = [Recommendation(product_id="F-\"1", reasons=[Reason(text=hard, quote=hard)])]
    text = format_answer(recommendations)
    assert RecommenderOutput.model_validate_json(text).recommendations == recommendations
    assert json.dumps(hard, ensure_ascii=False) in text
    assert len(text.split("\n")) == 10   # 글 안의 줄바꿈은 \\n으로 적혀 줄 수가 늘지 않는다


def test_sft_example_fields():
    example = SftExample(item_id="i1", prompt="앞", answer="뒤")
    assert SftExample.model_validate_json(example.model_dump_json()) == example


# ---- 엄격한 이유 규칙 ----

QUOTE = "잔존 만기가 짧은 국채에 투자해 이자 수익을 추구한다"
PRODUCT = Product(product_id="F-001", category="증권", product_type="단기금융", product_name="가상 채권 1호",
                  company="", risk_grade=6, description=f"위험등급 6등급. {QUOTE}. 총보수는 연 0.15%이다.")
IDS = ["F-001", "F-002"]
GOOD = "금리가 움직여도 가격이 덜 흔들려 짧게 맡길 돈에 맞습니다."


def problem(text=GOOD, quote=QUOTE, product=PRODUCT, numbers=frozenset(), ids=IDS, seen=frozenset()):
    return reason_problem(Reason(text=text, quote=quote), product, set(numbers), ids, set(seen))


def test_good_reason_passes():
    assert problem() is None


@pytest.mark.parametrize("kwargs", [
    {"quote": "원문에 전혀 없는 인용구입니다"},
    {"quote": "국채"},
    {"text": "총보수가 연 0.99%라서 비용 부담이 작은 편입니다."},
    {"text": "원금이 보장되므로 마음 편히 맡길 수 있습니다."},
    {"text": "단기 國債 위주라 가격이 크게 흔들리지 않습니다."}])
def test_rule_1_fact_check(kwargs):
    assert problem(**kwargs) == "사실 검증"


def test_rule_1_allows_numbers_from_the_product_and_the_customer():
    assert problem("총보수가 연 0.15%라서 비용 부담이 작은 편입니다.") is None
    text = "36개월 동안 천천히 굴릴 돈을 맡기기에 알맞습니다."
    assert problem(text) == "사실 검증"
    assert problem(text, numbers={"36"}) is None


def visible_case(before: int, tail: str = ".") -> Product:
    """인용이 설명의 before번째 글자에서 시작하는 상품."""
    return PRODUCT.model_copy(update={"description": "가" * (before - 1) + " " + QUOTE + tail})


def test_rule_2_quote_must_be_inside_the_visible_part():
    last_fit = DESCRIPTION_LIMIT - len(QUOTE)
    assert problem(product=visible_case(last_fit)) is None
    assert problem(product=visible_case(last_fit + 1)) == "안 보이는 인용"      # 한 글자가 잘린다
    assert problem(product=visible_case(DESCRIPTION_LIMIT + 5)) == "안 보이는 인용"


def test_rule_2_looks_at_the_widened_source_span():
    # 인용은 2,000자 안에 있지만, 사실 검증이 넓혀 담는 뒤의 부정어가 밖으로 나간다.
    product = visible_case(DESCRIPTION_LIMIT - len(QUOTE), tail="고 볼 수 없다.")
    assert problem(product=product) == "안 보이는 인용"


def test_rule_2_same_passage_seen_earlier_is_fine():
    description = f"{QUOTE}. {'가' * DESCRIPTION_LIMIT} {QUOTE}."
    assert problem(product=PRODUCT.model_copy(update={"description": description})) is None


def test_rule_2_visible_lookalike_with_another_number_does_not_count():
    # 앞의 "5100만 원"은 다른 숫자라 사실 검증이 건너뛰고 뒤의 "100만 원"을 고른다. 그 자리는 보이지 않는다.
    description = f"5100만 원 이상 넣을 수 있다. {'가' * DESCRIPTION_LIMIT} 100만 원 이상 넣을 수 있다."
    product = PRODUCT.model_copy(update={"description": description})
    assert problem(quote="100만 원 이상 넣을 수 있다", product=product) == "안 보이는 인용"


def sentence(length: int) -> str:
    return "가" * (length - 2) + "다."


@pytest.mark.parametrize("length,expected", [(14, "길이"), (15, None), (200, None), (201, "길이")])
def test_rule_3_length(length, expected):
    assert len(sentence(length)) == length
    assert problem(sentence(length)) == expected


@pytest.mark.parametrize("text", [
    QUOTE + ".",                                              # 같다
    "잔존 만기가 짧은 '국채'에, 투자해 이자수익을 추구한다!",         # 공백과 문장부호만 다르다
    "만기가 짧은 국채에 투자해 이자 수익을 추구한다.",              # 인용이 글을 품는다
    f"이 상품은 {QUOTE}고 하니 짧게 맡기기 좋습니다."])            # 글이 인용을 품는다
def test_rule_4_copying(text):
    assert problem(text) == "베낌"


def test_rule_4_ignores_symbols_but_keeps_digits_and_letters():
    product = PRODUCT.model_copy(update={"description": "국채 + 통안채 = 60% 이상을 담는 상품이다."})
    quote = "국채 + 통안채 = 60% 이상을 담는 상품이다"
    assert problem("국채 통안채 60 이상을 담는 상품이다.", quote, product) == "베낌"
    assert problem("국채와 통안채 60 이상을 담는 상품이다.", quote, product) is None


def test_rule_4_compares_with_the_widened_quote_too():
    # 모델의 인용은 낱말 중간에서 끊겼지만, 자료에는 낱말 끝까지 넓힌 원문이 들어간다.
    text = "국채에 투자해 이자 수익을 추구한다."
    assert problem(text, quote="잔존 만기가 짧은 국채에 투자해 이자 수익을 추구") == "베낌"


@pytest.mark.parametrize("word", ["F-001", "F-002", "후보", "정답", "JSON", "quote", "product_id", "상품 설명"])
def test_rule_5_banned_words(word):
    assert problem(f"{word}에 따르면 짧게 맡길 돈을 두기에 좋습니다.") == "금지 낱말"


def test_rule_5_other_words_pass():
    assert problem("이 상품의 설명을 보면 짧게 맡길 돈을 두기에 좋습니다.") is None


def test_rule_5_takes_a_one_shot_iterable_of_ids():
    text = "F-002보다 짧게 맡길 돈을 두기에 더 좋습니다."
    assert problem(text, ids=iter(IDS)) == "금지 낱말"


@pytest.mark.parametrize("text", [
    "금리가 움직여도 가격이\n덜 흔들려 짧게 맡기기 좋습니다.",
    "금리가 움직여도 가격이\r\n덜 흔들려 짧게 맡기기 좋습니다.",
    GOOD + "\n",
    "금리가 움직여도 가격이 덜 흔들려 짧게 맡기기 좋습니다",
    "금리가 움직여도 가격이 덜 흔들려 짧게 맡기기 좋음."])
def test_rule_6_sentence_shape(text):
    assert problem(text) == "문장 모양"


def test_rule_6_polite_ending_passes():
    assert problem("금리가 움직여도 가격이 덜 흔들려 짧게 맡기기 좋아요.") is None


def test_rule_7_duplicates_ignore_whitespace():
    seen = {reason_key(GOOD)}
    assert problem(seen=seen) == "중복"
    assert problem(GOOD.replace(" ", "  "), seen=seen) == "중복"
    assert problem("짧게 맡길 돈을 두기에 부담이 작은 상품입니다.", seen=seen) is None


def test_reason_problem_does_not_change_seen():
    seen: set[str] = set()
    assert reason_problem(Reason(text=GOOD, quote=QUOTE), PRODUCT, set(), IDS, seen) is None
    assert seen == set()


def test_first_broken_rule_is_named():
    hidden = visible_case(DESCRIPTION_LIMIT + 5)
    assert problem("짧다", quote="원문에 전혀 없는 인용구입니다", product=hidden) == "사실 검증"
    assert problem("짧다", product=hidden) == "안 보이는 인용"
    assert problem("국채에 투자해") == "길이"
    assert problem(f"후보: {QUOTE}") == "베낌"
    assert problem("후보 가운데 짧게 맡길 돈을 두기에 좋음") == "금지 낱말"
    no_end = "짧게 맡길 돈을 두기에 부담이 작은 상품"
    assert problem(no_end, seen={reason_key(no_end)}) == "문장 모양"
