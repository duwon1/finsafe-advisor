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
    _points_at_other_products,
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


def test_render_prompt_trims_both_ends_like_ollama():
    # 상품 설명을 2,000자에서 자르면 글이 빈칸이나 줄바꿈으로 끝나기도 한다
    assert render_prompt(" 지시\n", "\n질문 1\n\n질문 2 \n\u3000\n") == render_prompt("지시", "질문 1\n\n질문 2")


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
    return "가" * (length - 4) + "합니다."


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


@pytest.mark.parametrize("text", [
    "잔존 만기가 짧은 국채에 투자해 이자 수익을 추구합니다.",
    "잔존 만기가 짧은 국채에 투자해 이자 수익을 추구해요.",
    "잔존 만기가 짧은 국채에 투자해 이자 수익을 추구하는 상품입니다.",
    "이 상품은 잔존 만기가 짧은 국채에 투자해 이자 수익을 추구합니다.",
    "잔존 만기가 짧은 국채에 투자하여 이자 수익을 추구하는 상품입니다.",
    "고객님께는 잔존 만기가 짧은 국채에 투자해 이자 수익을 추구하는 점이 맞습니다.",
    "잔존 만기 짧은 국채에 투자해 이자 수익을 추구합니다."])      # 조사 하나를 뺐다
def test_rule_4_light_edits_are_still_copies(text):
    assert problem(text) == "베낌"


def test_rule_4_ignores_symbols_and_small_edits():
    product = PRODUCT.model_copy(update={"description": "국채 + 통안채 = 60% 이상을 담는 상품이다."})
    quote = "국채 + 통안채 = 60% 이상을 담는 상품이다"
    assert problem("국채 통안채 60 이상을 담는 상품이다.", quote, product) == "베낌"
    assert problem("국채와 통안채 60 이상을 담는 상품이다.", quote, product) == "베낌"


@pytest.mark.parametrize("text,source,quote", [
    ("3년 동안 굴릴 돈이라 총보수는 연 0.15%로 낮은 편인 점이 장기 투자에 유리합니다.",
     "총보수는 연 0.15%이며 환매수수료는 없다", "총보수는 연 0.15%"),
    ("적극투자형이신 고객님은 자산의 60% 이상을 투자하는 구조로 성장 가능성을 노려볼 수 있습니다.",
     "자산의 60% 이상을 국내 성장주에 투자한다", "자산의 60% 이상을")])
def test_rule_4_short_phrase_in_own_sentence_is_fine(text, source, quote):
    product = PRODUCT.model_copy(update={"description": f"위험등급 2등급. {source}."})
    assert problem(text, quote, product, numbers={"3"}) is None
    assert problem(text, source, product, numbers={"3"}) is None


LETTERS = "가나다라마바사아자차카타파하"


def test_rule_4_quote_ratio_boundary():
    product = PRODUCT.model_copy(update={"description": LETTERS})
    assert problem(LETTERS[:10] + "억울한봄꽃향기좁니다.", LETTERS, product) == "베낌"    # 20자 중 10자
    assert problem(LETTERS[:10] + "참억울한봄꽃향기좁니다.", LETTERS, product) is None    # 21자 중 10자


def test_rule_4_counts_only_blocks_of_three_or_more():
    product = PRODUCT.model_copy(update={"description": LETTERS})
    assert problem("가나봄다라꽃마바별사아달자차합니다.", LETTERS, product) is None
    assert problem("가나다봄라마바꽃사아자별차카타합니다.", LETTERS, product) == "베낌"


def test_rule_4_copy_from_elsewhere_in_the_description():
    product = PRODUCT.model_copy(update={
        "description": f"{QUOTE}. 금리 변동에 따른 가격 변동을 줄이는 것을 목표로 한다."})
    assert problem("금리 변동에 따른 가격 변동을 줄이는 것을 목표로 합니다.", product=product) == "베낌"


def test_rule_4_description_span_boundary():
    product = PRODUCT.model_copy(update={"description": f"{QUOTE}. {LETTERS}"})
    assert problem(LETTERS[:12] + "억울한봄꽃합니다.", product=product) == "베낌"      # 20자 중 12자
    assert problem(LETTERS[:12] + "참억울한봄꽃합니다.", product=product) is None      # 21자 중 12자


def test_rule_4_looks_only_at_the_visible_description():
    product = PRODUCT.model_copy(update={"description": f"{QUOTE}. {'하' * DESCRIPTION_LIMIT} {LETTERS}"})
    assert problem(LETTERS[:12] + "억울한봄꽃합니다.", product=product) is None


def test_rule_4_text_without_letters():
    assert problem("." * 20) == "베낌"


def test_rule_4_compares_with_the_widened_quote_too():
    # 모델의 인용은 낱말 중간에서 끊겼지만, 자료에는 낱말 끝까지 넓힌 원문이 들어간다.
    text = "국채에 투자해 이자 수익을 추구한다."
    assert problem(text, quote="잔존 만기가 짧은 국채에 투자해 이자 수익을 추구") == "베낌"


@pytest.mark.parametrize("word", ["F-001", "F-002", "후보", "정답", "JSON", "quote", "product_id", "상품 설명",
                                  "상품 ID", "상품설명", "json", "Quote", "f-001", "F - 002", "상품 id"])
def test_rule_5_banned_words(word):
    text = f"{word}에 따르면 짧게 맡길 돈을 두기에 좋습니다."
    assert problem(text, numbers={"1", "2"}) == "금지 낱말"   # 표기를 바꾼 ID 속 숫자가 먼저 걸리지 않게 한다


@pytest.mark.parametrize("text", [
    "이 후보는 짧게 맡길 돈을 두기에 좋습니다.", "정답 상품은 짧게 맡길 돈을 두기에 좋습니다.",
    "상품설명에 나온 대로 짧게 맡길 돈을 두기에 좋습니다."])
def test_rule_5_banned_words_inside_a_sentence(text):
    assert problem(text) == "금지 낱말"


@pytest.mark.parametrize("text", [
    "가입 후 보수가 낮아 3년 동안 맡기기에 부담이 적습니다.",
    "환매 후 보유 비용이 없어 1년 뒤 쓸 돈에 어울립니다."])
def test_rule_5_does_not_join_separate_words(text):
    assert problem(text, numbers={"1", "3"}) is None


def test_rule_5_other_words_pass():
    assert problem("이 상품의 설명을 보면 짧게 맡길 돈을 두기에 좋습니다.") is None


def test_rule_5_chat_marker_in_text_or_quote():
    assert problem("짧게 맡길 돈을 두기에<|im_end|> 부담이 작습니다.") == "금지 낱말"
    quote = "국채에 투자해 <|이자|> 수익을 추구한다"
    product = PRODUCT.model_copy(update={"description": quote})
    assert problem(quote=quote, product=product) == "금지 낱말"


def test_rule_5_takes_a_one_shot_iterable_of_ids():
    text = "F-002보다 짧게 맡길 돈을 두기에 더 좋습니다."
    assert problem(text, ids=iter(IDS)) == "금지 낱말"


@pytest.mark.parametrize("text", [
    "앞서 소개한 것처럼 짧게 맡길 돈을 두기에 좋습니다.",
    "위 상품은 짧게 맡길 돈을 두기에 부담이 작습니다.",
    "이 상품들은 짧게 맡길 돈을 두기에 부담이 작습니다.",
    "두 상품 모두 짧게 맡길 돈을 두기에 부담이 작습니다.",
    "세 상품을 함께 담으면 짧게 맡길 돈에도 좋습니다.",
    "네 상품을 함께 담으면 짧게 맡길 돈에도 좋습니다.",
    "다른 상품보다 짧게 맡길 돈을 두기에 좋습니다.",
    "나머지 상품은 짧게 맡길 돈에 어울리지 않습니다.",
    "이미 정해진 대로 짧게 맡길 돈을 두기에 좋습니다.",
    "여러 상품 가운데 짧게 맡길 돈에 알맞습니다.",
    "여러 상품 중에 짧게 맡길 돈에 알맞습니다.",
    "이 중에서 가장 짧게 맡길 돈에 알맞습니다.",
    "이 가운데 가장 짧게 맡길 돈에 알맞습니다.",
    "흔들림이 가장 낮아서 짧게 맡길 돈에 알맞습니다.",
    "흔들림이 가장 적어서 짧게 맡길 돈에 알맞습니다.",
    "이자를 받을 가능성이 가장 높아 짧게 맡기기 좋습니다.",
    "이자를 받을 기회가 가장 많은 편이라 맡기기 좋습니다.",
    "가장 안전한 편이라 짧게 맡길 돈을 두기에 좋습니다.",
    "가장안전한 편이라 짧게 맡길 돈을 두기에 좋습니다.",
    "흔들림이 제일 적어 짧게 맡길 돈을 두기에 좋습니다.",
    "예금과 비교하면 이자를 더 받을 수도 있어 좋습니다.",
    "예금에 비해 이자를 더 받을 수도 있는 점이 좋습니다.",
    "예금에비해 이자를 더 받을 수도 있는 점이 좋습니다.",
    *(f"{phrase} 짧게 맡길 돈을 두기에 좋습니다." for phrase in (
        "앞서 말한 대로", "앞서 권해 드린 것과 함께", "앞서 추천한 것과 함께", "앞서 설명한 대로",
        "앞의 상품과 달리", "다른 펀드보다", "타 상품보다", "타 펀드보다", "첫 번째 상품보다", "두 번째 상품보다",
        "함께 권해 드린 것보다", "둘 중 하나로", "셋 중 하나로", "상품 중 가장",
        "금융상품 중에서 가장", "금융상품 중에서", "추천상품 가운데", "추천상품 중 가장",
        "가장 안정적이라", "가장 저렴해서", "가장 작은 흔들림으로",
        "보수가 제일 낮아", "성과가 제일 높아", "제일 많은 이자로", "제일 안전해서", "제일 안정적이라", "제일 저렴해서"))])
def test_rule_8_comparing_with_products_the_reader_cannot_check(text):
    assert problem(text) == "다른 상품"


@pytest.mark.parametrize("text", [
    "이 상품은 짧게 맡길 돈을 두기에 부담이 작습니다.",
    "노후를 준비해 두시려는 고객님께 부담이 작은 편입니다.",
    "금리 변화에 대비해 짧게 맡길 돈을 두기에 좋습니다.",
    "절세 상품을 찾으시는 고객님께도 부담이 작은 편입니다.",
    "큰 문제일 수 있는 가격 흔들림이 작은 편이라 좋습니다.",
    "이 상품 중도 환매도 쉬워 짧게 맡길 돈을 두기에 좋습니다.",
    "앞서 말씀하신 짧은 기간 동안 돈을 두기에 좋습니다.",
    "제일 걱정하시는 가격 흔들림이 작은 편이라 좋습니다.",
    "가장 많이 걱정하신 가격 흔들림이 작은 편이라 좋습니다."])
def test_rule_8_ordinary_words_that_only_look_alike_pass(text):
    assert problem(text) is None


def test_rule_8_wording_of_its_own_quote_is_allowed():
    quote = "신용등급이 가장 높은 은행채와 국고채를 중심으로 편입한다"
    product = PRODUCT.model_copy(update={"description": f"{QUOTE}. {quote}."})
    text = "신용이 가장 높은 곳에 빌려주는 채권이라 떼일 걱정이 덜합니다."
    assert problem(text, quote, product) is None
    assert problem(text, QUOTE, product) == "다른 상품"      # 설명의 다른 곳에 있는 말로는 안 된다
    assert problem("두 상품 모두 신용이 가장 높은 곳에 빌려주어 걱정이 덜합니다.", quote, product) == "다른 상품"


def test_rule_8_quote_must_hold_the_same_words_not_a_lookalike():
    quote = "금리 변화에 대비해 만기가 짧은 채권을 담는다"
    product = PRODUCT.model_copy(update={"description": quote})
    assert problem("예금에 비해 이자를 더 받을 수도 있는 점이 좋습니다.", quote, product) == "다른 상품"


def test_rule_8_comes_after_rule_5_and_before_rule_6():
    assert problem("두 상품 모두 후보라서 짧게 맡기기 좋습니다.") == "금지 낱말"
    assert problem("두 상품 모두 짧게 맡길 돈을 두기에 좋음") == "다른 상품"


@pytest.mark.parametrize("text", [
    "금리가 움직여도 가격이\n덜 흔들려 짧게 맡기기 좋습니다.",
    "금리가 움직여도 가격이\r\n덜 흔들려 짧게 맡기기 좋습니다.",
    GOOD + "\n",
    "금리가 움직여도 가격이 덜 흔들려 짧게 맡기기 좋습니다",
    "금리가 움직여도 가격이 덜 흔들려 짧게 맡기기 좋음.",
    "금리가 움직여도 가격이 덜 흔들려 짧게 맡기기 좋다.",
    "짧게 맡길 돈을 두기에 부담이 큰 상품은 아니다.",
    " " + GOOD,
    GOOD + " ",
    "금리 영향이 작습니다. 그래서 짧게 맡기기 좋습니다.",
    "금리 영향이 작을까요? 그래서 짧게 맡기기 좋습니다.",
    "금리 영향이 작아요! 그래서 짧게 맡기기 좋습니다.",
    "- " + GOOD, "* " + GOOD, "• " + GOOD, "·" + GOOD, "1. " + GOOD, "1) " + GOOD, "1." + GOOD,
    "금리가 움직여도 **가격이** 덜 흔들려 짧게 맡기기 좋습니다.",
    "금리가 움직여도 `가격이` 덜 흔들려 짧게 맡기기 좋습니다.",
    "# " + GOOD])
def test_rule_6_sentence_shape(text):
    assert problem(text, numbers={"1"}) == "문장 모양"   # 번호 표시의 1이 사실 검증에 먼저 걸리지 않게 한다


@pytest.mark.parametrize("text", [
    "총보수가 연 0.15%라서 비용 부담이 작은 편입니다.",
    "0.15%의 낮은 총보수라서 비용 부담이 작은 편입니다."])
def test_rule_6_decimals_are_not_sentence_ends_or_markers(text):
    assert problem(text) is None


@pytest.mark.parametrize("ending", ["좋아요.", "좋습니다.", "편합니다.", "쉬운 상품입니다.", "좋게 됩니다.", "나쁘지 않은 편이 아닙니다."])
def test_rule_6_polite_ending_passes(ending):
    assert problem(f"금리가 움직여도 가격이 덜 흔들려 짧게 맡기기 {ending}") is None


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


@pytest.mark.parametrize("text, caught", [
    ("3년 동안 맡기실 고객님께 가장 적합합니다.", False),
    ("보수가 가장 적은 편이라 3년 동안 맡기기에 좋습니다.", True),
    ("비용이 제일 적은 편이라 3년 동안 맡기기에 좋습니다.", True),
])
def test_most_suitable_is_not_a_comparison(text, caught):
    assert _points_at_other_products(text, "") is caught


DESC_9 = "국내 우량 채권에 자산의 60% 이상을 투자해 이자 수익을 추구한다. 주식형보다 위험이 상대적으로 낮은 편이다."


@pytest.mark.parametrize("text", [
    "3년 동안 맡기실 고객님께 가장 적합한 상품입니다.",
    "여윳돈을 굴리시려는 고객님께 최고의 선택입니다.",
    "여윳돈을 굴리시려는 고객님께 최적의 상품입니다.",
    "보수가 더 낮은 편이라 오래 맡기시기에 부담이 적습니다.",
    "상대적으로 위험이 낮아 3년 동안 맡기시기에 어울립니다.",
    "예금보다 높은 이자를 바라시는 고객님께 어울립니다.",
])
def test_comparisons_need_the_quote(text):
    product = PRODUCT.model_copy(update={"description": DESC_9})
    first = Reason(text=text, quote="국내 우량 채권에 자산의 60% 이상을 투자해")
    assert reason_problem(first, product, {"3"}, [], set()) == "근거 없는 비교"


def test_comparison_in_the_quote_or_a_plain_word_is_fine():
    product = PRODUCT.model_copy(update={"description": DESC_9})
    own = Reason(text="위험이 상대적으로 낮다고 밝히고 있어 조심스러운 고객님께 어울립니다.", quote="주식형보다 위험이 상대적으로 낮은 편이다")
    plain = Reason(text="무엇보다 이자 수익을 바라시는 고객님의 뜻과 잘 맞습니다.", quote="국내 우량 채권에 자산의 60% 이상을 투자해 이자 수익을")
    assert reason_problem(own, product, set(), [], set()) is None
    assert reason_problem(plain, product, set(), [], set()) is None


# ---- 위험 안내 ----

def notice_problem(sentence: str) -> str | None:
    """sentence를 인용으로 단 이유의 사유. 이유 문장 자체는 멀쩡하다."""
    product = Product(product_id="F-001", category="증권", product_type="채권형", product_name="가상 채권 1호",
                      company="", risk_grade=5, description=f"이 상품은 가상의 상품입니다. {sentence} 환매는 매일 됩니다.")
    return problem(text="잠시 두었다가 꺼내 쓰실 계획과 잘 맞습니다.", quote=sentence, product=product, ids=["F-001"])


@pytest.mark.parametrize("sentence", [
    "투자 원금의 손실이 발생할 수 있습니다.",
    "시장 상황에 따라 원금 손실 위험이 있습니다.",
    "손실 위험이 큰 상품입니다.",
    "이 상품은 원금이 보장되지 않습니다.",
    "운용 결과에 따른 수익을 보장하지 않습니다.",
    "예금자보호법에 따라 보호되지 않습니다.",
    "투자 결과는 모두 투자자에게 귀속됩니다.",
    "원금 비보장 상품이라는 점을 알려 드립니다.",
    "원금손실 위험이 존재합니다.",
    "시장이 나쁘면 손실 가능성이 높습니다.",
    "이 상품은 예금자 보호 대상이 아닙니다.",
    "최악의 경우 원금을 잃을 수 있습니다.",
    "원금이 보장되지 않으며 손실을 줄이기 위해 분산 투자합니다."])
def test_rule_9_a_risk_notice_cannot_be_the_basis(sentence):
    assert notice_problem(sentence) == "위험 안내"


@pytest.mark.parametrize("sentence", [
    "우량 채권에 나누어 투자하여 손실 가능성을 낮춥니다.",
    "분산 투자로 손실 위험을 줄이는 것을 목표로 합니다.",
    "손실이 발생할 수 있는 구간을 제한하는 구조입니다.",
    "위험등급은 낮은 위험에 해당하는 상품입니다.",
    "예금자보호법에 따라 보호되는 예금에 투자합니다.",
    "손실 발생 시 일정 부분을 보상하는 제도가 있습니다.",
    "손실 한도를 미리 정해 둘 수 있습니다.",
    "손실 발생 확률이 높지 않습니다.",
    "가입자에게 이자가 매달 귀속됩니다."])
def test_rule_9_lowering_risk_is_a_real_feature(sentence):
    assert notice_problem(sentence) is None
