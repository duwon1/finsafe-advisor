"""추천한 상품을 견주고 물음에 답하기(agents/explain.py). 근거가 상품 정보나 낱말 풀이에 있는 문장만 내보낸다."""
import pytest

from agents.explain import ALWAYS, ANSWER_SYSTEM_PROMPT, COMPARE_SYSTEM_PROMPT, TALK_LIMIT, answer, compare, terms_in, without_number
from agents.llm import FakeLLM
from core.fixtures import load_terms
from core.models import Term

RISE = "금리가 오르면 채권 가격이 내려 손실이 발생할 수 있다"
WHOLE = f"원금이 보장되지 않으며, {RISE}."
DURATION = Term(word="듀레이션", meaning="채권에 투자한 돈을 돌려받는 데 걸리는 평균 기간. 길수록 금리가 바뀔 때 채권 값이 크게 움직인다.", source="우체국 금융용어사전, 직접 고침")
ORDER = "1번이 2번보다 더 위험합니다."


@pytest.fixture
def pair(product_by_id):
    return [product_by_id["F-003"], product_by_id["F-002"]]   # 5등급, 6등급


@pytest.fixture
def hard(pair):
    """어려운 낱말이 글에 든 상품."""
    return [pair[0].model_copy(update={"description": pair[0].description + " 듀레이션은 3년 안팎이다."}), pair[1]]


def said(text, quote, number=1):
    return {"product_number": number, "text": text, "quote": quote}


def ask(pair, *sentences, where="상품 정보", talk=(), terms=(DURATION,), question="2번 자세히 알려 주세요"):
    llm = FakeLLM([{"where": where, "sentences": list(sentences)}])
    return answer(question, pair, ORDER, list(talk), list(terms), llm), llm


# ---- 답하기 ----

def test_a_sentence_goes_out_with_the_whole_sentence_it_came_from(pair):
    got, _ = ask(pair, said("금리가 오르면 손해를 볼 수 있어요.", RISE, 2))
    assert (got.where, got.dropped) == ("상품 정보", 0)
    [line] = got.lines
    assert (line.text, line.source.label, line.source.text) == ("금리가 오르면 손해를 볼 수 있어요.", "2번 상품 설명", WHOLE)


@pytest.mark.parametrize("text, quote", [
    ("수익이 잘 나요.", "수익률이 업계에서 가장 높다"),               # 지어낸 근거
    ("총보수는 연 0.9%예요.", "총보수는 연 0.22%이며"),               # 상품 정보에 없는 숫자
    ("金利가 오르면 손해를 볼 수 있어요.", RISE),                      # 한자
    ("", RISE),
])
def test_a_sentence_without_real_ground_is_left_out(pair, text, quote):
    got, _ = ask(pair, said(text, quote, 2), said("환매수수료는 없어요.", "환매수수료는 없다. 최소 가입 금액은", 2))
    assert [line.text for line in got.lines] == ["환매수수료는 없어요."] and got.dropped == 1


def test_the_ground_must_be_in_the_product_it_talks_about(pair):
    got, _ = ask(pair, said("환매수수료가 없어요.", "총보수는 연 0.22%이며 환매수수료는 없다", 1))   # 2번의 글이다
    assert got.lines == [] and got.dropped == 1


def test_product_numbers_are_not_taken_for_facts(pair):
    """"1번"의 1은 상품 정보의 숫자가 아니라 상품을 가리키는 번호다. 견준 상품의 위험등급도 말할 수 있다."""
    line = "위험등급: 5등급 (1등급이 가장 위험, 6등급이 가장 안전)"
    got, _ = ask(pair, said("1번은 5등급이고 2번은 6등급이라 1번이 더 위험해요.", line, 1))
    assert got.dropped == 0 and (got.lines[0].source.label, got.lines[0].source.text) == ("1번 상품 정보", line)


@pytest.mark.parametrize("quote, label, text", [
    (ORDER, "위험등급 비교", ORDER),
    ("위험등급: 6등급", "2번 상품 정보", "위험등급: 6등급 (1등급이 가장 위험, 6등급이 가장 안전)"),
])
def test_which_is_safer_can_be_answered(pair, quote, label, text):
    """검토에서 찾음: 화면이 권하는 "둘 중 더 안전한 상품은 무엇인가요?"의 맞는 답이 빠졌다."""
    got, _ = ask(pair, said("2번이 1번보다 더 안전해요.", quote, 2))
    assert got.dropped == 0 and (got.lines[0].source.label, got.lines[0].source.text) == (label, text)


def test_half_of_a_field_is_not_a_ground(pair):
    got, _ = ask(pair, said("원금 보장.", "원금 보장 여부: 보장", 2))   # "보장 아님"의 앞부분이다
    assert got.lines == []


@pytest.mark.parametrize("text", [
    "한 달에 1번 환매할 수 있어요.",     # 횟수는 상품 번호가 아니다
    "3번이 가장 안전해요.",              # 보여 준 상품은 둘뿐이다
    "1번은 6등급이에요.",                # 6등급은 2번이다
])
def test_a_number_that_only_looks_like_a_product_is_checked(pair, text):
    got, _ = ask(pair, said(text, "국고채와 특수채에 투자한다", 1))
    assert got.lines == [] and got.dropped == 1


def test_the_model_is_told_to_speak_of_one_product_at_a_time():
    assert "한 문장에는 상품 하나만" in ANSWER_SYSTEM_PROMPT


def test_a_word_is_explained_from_the_word_list(hard):
    got, _ = ask(hard, said("돈을 돌려받는 데 걸리는 평균 기간이에요.", "돌려받는 데 걸리는 평균 기간", None), where="낱말 풀이", question="듀레이션이 뭐예요?")
    [line] = got.lines
    assert line.source.label == "낱말 풀이: 듀레이션 (우체국 금융용어사전, 직접 고침)" and line.source.text == DURATION.meaning


def test_a_word_that_is_not_in_the_products_cannot_be_a_ground(pair):
    got, _ = ask(pair, said("평균 기간이에요.", "돌려받는 데 걸리는 평균 기간", None), where="낱말 풀이")
    assert got.lines == [] and got.dropped == 1


@pytest.mark.parametrize("where", ["추천한 까닭", "없음", "답할 수 없음", "어느 상품인지 모름"])
def test_other_answers_carry_no_sentences_of_the_model(pair, where):
    got, _ = ask(pair, said("제 생각에는 좋아요.", RISE, 2), where=where)
    assert (got.where, got.lines, got.dropped) == (where, [], 0)


def test_an_answer_that_cannot_be_read(pair):
    assert answer("수수료는요?", pair, ORDER, [], [], FakeLLM(["not json"])).where == "못 읽음"


def test_with_one_product_the_number_may_be_left_out(product_by_id):
    got, _ = ask([product_by_id["F-002"]], said("금리가 오르면 손해를 볼 수 있어요.", RISE, None))
    assert got.lines[0].source.label == "상품 설명"   # 상품이 하나면 번호를 붙이지 않는다


def test_the_model_is_given_everything_it_may_use(hard):
    _, llm = ask(hard, talk=[("고객", "노후 자금이에요"), ("AI", "두 상품을 찾았어요.")])
    [call] = llm.calls
    assert call["system"] == ANSWER_SYSTEM_PROMPT and "절대 지어내지 마세요" in call["system"]
    for part in (hard[0].description, hard[1].description, ORDER, DURATION.meaning, "고객: 노후 자금이에요", "AI: 두 상품을 찾았어요.", "2번 자세히 알려 주세요"):
        assert part in call["user"]


def test_a_long_talk_keeps_the_latest_words(pair):
    talk = [("고객", f"{n:02d}" + "가" * 298) for n in range(20)]
    _, llm = ask(pair, talk=talk)
    assert "고객: 19가" in llm.calls[0]["user"] and "고객: 00가" not in llm.calls[0]["user"]
    assert llm.calls[0]["user"].count("가" * 298) == TALK_LIMIT // 300


# ---- 견주기 ----

def pairs(*items):
    return {"products": [{"product_number": n, "invests": {"text": a, "quote": b}, "loses": {"text": c, "quote": d}} for n, (a, b, c, d) in enumerate(items, 1)]}


def test_each_product_says_what_it_buys_and_when_it_loses(pair):
    llm = FakeLLM([pairs(("국고채와 특수채에 투자해요.", "국고채와 특수채에 투자한다", "금리가 오를 때 손해가 커질 수 있어요.", "금리 상승기에는 단기채권 펀드보다 손실 폭이 클 수 있다"),
                         ("짧은 국채에 투자해요.", "잔존 만기 1년 이내의 국채와 통안채에 투자한다", "금리가 오르면 손해를 볼 수 있어요.", RISE))])
    got = compare(pair, llm)
    assert [line.text for line in got.lines["F-003"]] == ["국고채와 특수채에 투자해요.", "금리가 오를 때 손해가 커질 수 있어요."]
    assert got.lines["F-002"][1].source.text == WHOLE and got.lines["F-002"][1].source.label == "상품 설명" and got.dropped == 0
    assert llm.calls[0]["system"] == COMPARE_SYSTEM_PROMPT and pair[1].description in llm.calls[0]["user"]


def test_what_is_not_written_is_left_empty_and_what_is_made_up_is_left_out(pair):
    got = compare(pair, FakeLLM([pairs(("국채에 투자해요.", "국고채와 특수채에 투자한다", "", ""), ("안전해요.", "지어낸 구절이라 설명에 없다", "금리가 오르면 손해를 볼 수 있어요.", RISE))]))
    assert [len(got.lines[p.product_id]) for p in pair] == [1, 1] and got.dropped == 1   # 빈 칸은 뺀 문장으로 세지 않는다


def test_each_introduction_goes_to_the_product_it_names(pair):
    """검토에서 찾음: 순서를 바꾸어 답하면 다른 상품의 위험을 알려 줄 수 있었다."""
    swapped = pairs(("짧은 국채에 투자해요.", "잔존 만기 1년 이내의 국채와 통안채에 투자한다", "", ""), ("국고채에 투자해요.", "국고채와 특수채에 투자한다", "", ""))
    for one, number in zip(swapped["products"], (2, 1)):
        one["product_number"] = number
    got = compare(pair, FakeLLM([swapped]))
    assert [got.lines[p.product_id][0].text for p in pair] == ["국고채에 투자해요.", "짧은 국채에 투자해요."]
    swapped["products"][0]["product_number"] = 1   # 두 번 나온 번호는 어느 쪽이 맞는지 알 수 없다
    assert compare(pair, FakeLLM([swapped])).lines == {"F-003": [], "F-002": []}


def test_products_are_shown_even_if_the_comparison_cannot_be_read(pair):
    got = compare(pair, FakeLLM(["not json"]))
    assert got.lines == {"F-003": [], "F-002": []} and got.dropped == 0


# ---- 낱말 풀이 ----

def test_only_words_written_in_the_products_are_given(pair):
    other = Term(word="환헤지", meaning="m", source="직접 씀")
    spaced = Term(word="환매 수수료", meaning="m", source="직접 씀")
    assert terms_in(pair, [DURATION, other, spaced]) == [spaced]   # 띄어쓰기는 보지 않는다


def test_facts_that_must_not_come_from_memory_are_always_shown(pair):
    always = [t for t in load_terms() if t.word in ALWAYS]
    assert len(always) == len(ALWAYS) == 6 and [t for t in terms_in(pair, load_terms()) if t in always] == always
    for words in ("1억 원까지", "숫자가 작을수록 위험", "빚을 갚는 데 쓰이지 않습니다", "더 물어내지"):
        assert any(words in t.meaning for t in always), words


def test_what_a_fund_is_can_be_answered():
    """"펀드가 정확히 뭐임?"에 환매의 뜻을 답했다. 낱말 풀이에 펀드가 없었다."""
    assert "여러 사람의 돈을 모아" in next(t for t in load_terms() if t.word == "펀드").meaning


def test_the_remaining_life_of_the_bonds_is_not_the_end_of_the_fund():
    """"만기 언제야"에 펀드가 담은 채권의 잔존 만기를 답했다."""
    assert "펀드의 만기가 아니다" in next(t for t in load_terms() if t.word == "잔존 만기").meaning


# ---- 설명 글 말고 다른 칸 ----

@pytest.fixture
def detailed(pair):
    return [pair[0].model_copy(update={"details": {"만기": "7년", "지난 수익률": "-8.4% (기준 6개월)"}}), pair[1]]


def test_the_other_fields_are_read_and_can_be_the_ground(detailed):
    got, llm = ask(detailed, said("만기는 7년이에요.", "만기: 7년"), said("6개월 동안 8.4% 떨어졌어요.", "지난 수익률: -8.4% (기준 6개월)"))
    assert "만기: 7년" in llm.calls[0]["user"].split("2번 상품")[0]
    assert [(line.text, line.source.label, line.source.text) for line in got.lines] == [
        ("만기는 7년이에요.", "1번 상품 정보", "만기: 7년"), ("6개월 동안 8.4% 떨어졌어요.", "1번 상품 정보", "지난 수익률: -8.4% (기준 6개월)")]


def test_the_whole_value_of_a_field_is_enough(detailed):
    """모델은 칸 이름을 빼고 값만 대기도 한다. 짧은 조각은 뜻이 뒤집힐 수 있어 받지 않는다."""
    down = "6개월 동안 8.4% 떨어졌어요."
    got, _ = ask(detailed, said(down, "-8.4% (기준 6개월)"), said(down, "8.4%"), said(down, "-8.4%(기준 6개월)"))
    assert [line.source.text for line in got.lines] == ["지난 수익률: -8.4% (기준 6개월)"] * 2 and got.dropped == 1


def test_a_long_field_is_shown_by_the_sentence_like_the_description(detailed):
    """공시의 칸에는 글이 길게 들어 있다. 댄 구절이 든 문장을 처음부터 끝까지 보여 줘서, 끝에 오는 부정이 잘리지 않게 한다."""
    detailed[0].details["환매수수료"] = "3개월 안에 환매하면 이익금의 70%를 낸다. 3개월이 지나 환매하면 수수료를 내지 않는다."
    got, _ = ask(detailed, said("3개월이 지나면 수수료가 없어요.", "3개월이 지나 환매하면 수수료를"))
    assert [(line.source.label, line.source.text) for line in got.lines] == [("1번 상품 정보", "환매수수료: 3개월이 지나 환매하면 수수료를 내지 않는다.")]


def test_a_value_that_two_fields_share_does_not_say_which(detailed):
    detailed[0].details["환매 제한"] = "7년"
    got, _ = ask(detailed, said("만기는 7년이에요.", "7년"))
    assert got.lines == [] and got.dropped == 1


def test_long_words_that_two_fields_share_do_not_say_which(detailed):
    same = "가입한 날부터 3년이 지나야 할 수 있다."
    detailed[0].details.update({"추가 납입": same, "중도환매": same})
    got, _ = ask(detailed, said("3년이 지나야 해요.", same), said("3년이 지나야 해요.", "3년이 지나야 할 수 있다"), said("3년이 지나야 뺄 수 있어요.", f"중도환매: {same}"))
    assert [line.source.text for line in got.lines] == [f"중도환매: {same}"] and got.dropped == 2


def test_a_field_with_line_breaks_cannot_be_cut_at_the_break(detailed):
    """줄이 바뀐 곳에서 잘리면 "없음"만 근거로 나가 뜻이 뒤집힌다."""
    detailed[0].details.update({"환매수수료": "없음\n단, 90일 안에 환매하면 이익금의 70%를 낸다.", "빈 칸": " "})
    got, llm = ask(detailed, said("환매수수료는 없어요.", "환매수수료: 없음"), said("아무 말이에요.", ""))
    assert got.lines == [] and "환매수수료: 없음 단, 90일 안에 환매하면 이익금의 70%를 낸다." in llm.calls[0]["user"] and "빈 칸" not in llm.calls[0]["user"]


def test_a_number_of_another_product_field_is_not_a_ground(detailed):
    got, _ = ask(detailed, said("만기는 7년이에요.", "만기: 7년", 2), said("만기는 9년이에요.", "만기: 7년"))
    assert got.lines == [] and got.dropped == 2


def test_the_short_introduction_reads_only_the_description(detailed):
    """칸까지 읽히면 모든 상품의 손해 이야기가 "최대 100%"로 같아진다."""
    llm = FakeLLM([{"products": [{"product_number": n, "invests": {"text": "", "quote": ""}, "loses": {"text": "7년이에요.", "quote": "만기: 7년"}} for n in (1, 2)]}])
    got = compare(detailed, llm)
    assert "만기: 7년" not in llm.calls[0]["user"] and got.lines[detailed[0].product_id] == []


def test_the_number_becomes_this_product_but_counts_stay():
    assert without_number("1번 상품은 안전해요. 1번에는 수수료가 없고 1번만 보호돼요.") == "이 상품은 안전해요. 이 상품에는 수수료가 없고 이 상품만 보호돼요."
    assert without_number("이자는 한 달에 1번 들어와요. 11번은 몰라요.") == "이자는 한 달에 1번 들어와요. 11번은 몰라요."


@pytest.mark.parametrize("quote", [ORDER, f"[위험등급 비교]\n{ORDER}"])
def test_the_order_is_ground_even_with_its_heading(pair, quote):
    """AI가 제목까지 베낄 때가 있다."""
    got, _ = ask(pair, said("1번이 2번보다 더 위험합니다.", quote, None))
    assert [line.text for line in got.lines] == ["1번이 2번보다 더 위험합니다."]


# ---- 떨어진 구절을 이어 붙인 근거 ----

FEE_LINE, FREE = "총보수: 연 0.22%", "총보수는 연 0.22%이며 환매수수료는 없다."


@pytest.mark.parametrize("quote", [
    f"{FEE_LINE}\n{FREE}",                                   # 칸 하나와 설명의 문장
    "투자위험등급 6등급(매우 낮은 위험). " + FREE,           # 설명에서 떨어져 있는 두 문장
    f"{FREE} ... {WHOLE}"])
def test_a_quote_joined_from_real_pieces_shows_every_whole_sentence(pair, quote):
    """실제 모델에서 이어 물은 26번 중 4번이 맞는 답인데도 이래서 나가지 못했다 (2026-12-28)."""
    got, _ = ask(pair, said("총보수는 연 0.22%이고 환매수수료는 없습니다.", quote, 2))
    [line] = got.lines
    assert "환매수수료는 없다." in line.source.text and got.dropped == 0


@pytest.mark.parametrize("quote", [f"{FEE_LINE}\n원금이 언제나 보장되는 안전한 상품이다.", f"{FREE} 수익률은 해마다 오른다.", f"{FREE} 없다."])
def test_one_invented_piece_still_drops_the_sentence(pair, quote):
    got, _ = ask(pair, said("환매수수료는 없습니다.", quote, 2))
    assert got.lines == [] and got.dropped == 1
