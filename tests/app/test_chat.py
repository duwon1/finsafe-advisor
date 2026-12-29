"""고객 대화(app/chat.py). 가짜 모델로 되묻기부터 상담 요약까지 돌린다."""
import pytest

from agents.caution import CAUTION_SYSTEM_PROMPT, NOT_PROTECTED
from agents.explain import COMPARE_SYSTEM_PROMPT, Answer, Line, Source
from agents.free import CHECK_SYSTEM_PROMPT, FREE_SYSTEM_PROMPT
from agents.general import GENERAL_SYSTEM_PROMPT
from agents.llm import FakeLLM
from agents.needs import INSURANCE_SYSTEM_PROMPT
from agents.understanding import CHOICE_SYSTEM_PROMPT, MOMENT_SYSTEM_PROMPT
from agents.web import Page
from app import chat as c
from app import quiz as q
from app.chat import TalkState
from core.fixtures import load_products
from core.models import Product
from search.embedder import FakeEmbedder, SearchError
from search.index import Retriever, build_index

FEE = "총보수는 연 0.15%이며 환매수수료는 없다"
LOSS = "투자원금의 손실이 발생할 수 있다"
WHOLE_LOSS = f"예금자보호법에 따라 보호되지 않는 실적배당상품으로, {LOSS}."
RISE = "금리가 오르면 채권 가격이 내려 손실이 발생할 수 있다"
WHOLE_RISE = f"원금이 보장되지 않으며, {RISE}."
WHEN = "금리가 오를 때"
DEPOSIT = Product(product_id="D-1", category="예금", product_type="정기예금", product_name="든든 정기예금", company="",
                  principal_protected=True, description="만기까지 연 3.0% 이자를 준다. 예금자보호법에 따라 1억 원까지 보호된다.")
NAMES = {**{p.product_id: p.product_name for p in load_products()}, "D-1": DEPOSIT.product_name}
MMF, BOND = NAMES["F-001"], NAMES["F-002"]


def turn(kind, number=None):
    return {"kind": kind, "product_number": number}


class Ear(FakeLLM):
    """보험을 찾느냐고 물으면 병원비를 말한 고객만 그렇다고 한다. 다른 물음에는 정한 답을 차례로 준다."""

    def chat_json(self, system, user, schema):
        if system == INSURANCE_SYSTEM_PROMPT:
            return schema(wants_insurance="병원비" in user)
        return super().chat_json(system, user, schema)


class Picker(FakeLLM):
    """상품 ID로 정해 둔 답을, 그 상품이 후보에서 몇 번인지로 바꾸어 답한다."""

    def chat_json(self, system, user, schema):
        self.calls.append({"system": system, "user": user, "schema": schema})
        names = [line.removeprefix("  이름: ") for line in user.splitlines() if line.startswith("  이름: ")]
        return schema(picks=[names.index(NAMES[pid]) + 1 for pid in self.responses.pop(0)])


class Judge(FakeLLM):
    """주의 문장을 고르라고 하면 LOSS나 RISE가 든 설명에서는 그 문장을 고른다. 다른 물음에는 정한 답을 차례로 준다."""

    picked = 0   # 주의 문장을 찾으려고 부른 횟수

    def chat_json(self, system, user, schema):
        if system == CAUTION_SYSTEM_PROMPT:
            self.picked += 1
            return schema(lose_money=next((words for words in (RISE, LOSS) if words in user), ""), leave_early="", not_protected="", can_change="")
        return super().chat_json(system, user, schema)


class Guide(FakeLLM):
    """상품을 견주라고 하면 손해 문장을 근거로 한 줄씩 소개하고, 언제 손해를 보느냐고 하면 글에 적힌 대로 답한다. 금융 상식은 knows에 적힌 것만 안다. 다른 물음에는 정한 답을 차례로 준다."""

    knows, thinks = "", ""   # thinks는 거절하는 대신 스스로 하는 답

    def chat_json(self, system, user, schema):
        if system == FREE_SYSTEM_PROMPT:
            self.free = user
            return schema(sentences=[self.thinks])
        if system == CHECK_SYSTEM_PROMPT:
            return schema(wrong=[])
        if system == GENERAL_SYSTEM_PROMPT:
            self.general = user   # 상식을 물었을 때 읽은 글
            return schema(found="있는 말" if self.knows else "답할 것이 아님", text=self.knows)
        if system == COMPARE_SYSTEM_PROMPT:
            shelves = user.split("번 상품\n")[1:]
            return schema(products=[{"product_number": n, "invests": {"text": "", "quote": ""},
                                     "loses": {"text": "손해를 볼 수 있어요.", "quote": next((w for w in (RISE, LOSS) if w in shelf), "없는 구절을 지어냈다")}}
                                    for n, shelf in enumerate(shelves, 1)])
        if system == MOMENT_SYSTEM_PROMPT:
            return schema(when=WHEN if RISE in user else "")
        return super().chat_json(system, user, schema)


def conditions(purpose=None, months=None, won=None, kind=None):
    return {"purpose": purpose, "period_months": months, "amount_won": won, "product_type": kind, "risk_preference": None}


def need(answer, quote=LOSS):
    return {"needs": [{"quote": quote, "answer": answer}]}


def told(*sentences, where="상품 정보"):
    return {"where": where, "sentences": [{"product_number": n, "text": text, "quote": quote} for n, text, quote in sentences]}


FULL, NONE = conditions("노후 자금", 36, 30000000), {"needs": []}
WISH = "노후 자금 3천만 원을 3년 맡기고 싶어요"


@pytest.fixture(autouse=True)
def in_order(monkeypatch):
    monkeypatch.setattr(q.random, "shuffle", lambda items: None)


@pytest.fixture
def make(customer_by_id, products, tmp_path, monkeypatch):
    monkeypatch.setenv("DECISION_LOG_DIR", str(tmp_path))

    def build(talk=(), pick=(), judge=(), guide=(), customer="C-A"):
        return c.Chat(customer_by_id[customer], products, Ear(list(talk)), Picker(list(pick)), Judge(list(judge)), Guide(list(guide)))
    return build


def recommended(make, talk=(), pick=(), judge=(), guide=()):
    """F-001(1번)과 F-002(2번)를 추천받은 상태의 대화."""
    chat = make([turn("원하는 것"), FULL, *talk], [["F-001", "F-002"], *pick], [NONE, *judge], guide)
    chat.say(WISH)
    return chat


# ---- 되묻고 추천하기 ----

def test_asks_one_missing_thing_at_a_time_and_continues(make):
    chat = make([turn("원하는 것"), conditions(), turn("원하는 것"), conditions(months=36), turn("원하는 것"), conditions(months=36, won=30000000)], [["F-001"]], [NONE])
    assert chat.say("안전한 거 추천해 주세요")[-1].text == c.QUESTIONS["period_months"]
    assert chat.say("3년이요")[-1].text == c.QUESTIONS["amount_won"]
    last = chat.say("3천만 원이요")[-1]   # 두 번 물었으므로 목적은 묻지 않는다
    assert [card.product_id for card in last.cards] == ["F-001"]
    assert chat.result.question == "안전한 거 추천해 주세요\n3년이요\n3천만 원이요"


def test_changed_mind_is_added_after_the_earlier_words(make):
    chat = recommended(make, [turn("원하는 것"), conditions("노후 자금", 12, 30000000)], [["F-001"]], [NONE])
    chat.say("아니다, 1년만 할게요")
    assert chat.result.question.splitlines() == [WISH, "아니다, 1년만 할게요"]
    assert chat.result.conditions.period_months == 12 and [s.product_id for s in chat.shown] == ["F-001"]


def test_does_not_know_goes_straight_to_a_recommendation(make):
    chat = make([turn("원하는 것"), conditions(), turn("그냥 추천"), conditions()], [["F-001"]], [NONE])
    chat.say("추천 좀요")
    assert chat.say("잘 모르겠습니다")[-1].cards


def test_tells_first_when_no_product_meets_a_need(make):
    chat = make([turn("원하는 것"), FULL, turn("좋아요")], [["F-001"]], [{"needs": ["원금 보장"]}, need("안 맞음")])
    first = chat.say("원금 보장되는 걸로 노후 자금 3천만 원 3년이요")[-1]
    assert first.text.startswith("'원금 보장' 조건에 맞는 상품은 찾지 못했습니다.") and first.cards == [] and chat.shown == []   # 모든 상품을 본 것이 아니다
    shown = chat.say("네 보여 주세요")[-1]
    assert [(n.need, n.answer) for n in shown.cards[0].needs] == [("원금 보장", "안 맞음")]


def test_no_thanks_after_a_missing_need(make):
    chat = make([turn("원하는 것"), FULL, turn("싫어요"), conditions()], [["F-001"]], [{"needs": ["원금 보장"]}, need("안 맞음")])
    chat.say("원금 보장되는 걸로 노후 자금 3천만 원 3년이요")
    assert chat.say("그럼 됐어요")[-1].text == c.NO_THANKS and chat.shown == []


def test_new_product_is_found_when_asked_again(make):
    chat = make([turn("원하는 것"), FULL, turn("원하는 것"), FULL], [["F-001"], ["D-1"]],
                [{"needs": ["원금 보장"]}, need("안 맞음"), {"needs": ["원금 보장"]}, need("맞음", "예금자보호법에 따라 1억 원까지 보호된다")])
    chat.say("원금 보장되는 걸로 노후 자금 3천만 원 3년이요")
    chat.add_product(DEPOSIT)
    last = chat.say("원금 보장되는 걸로 다시 찾아 주세요")[-1]
    assert [card.name for card in last.cards] == ["든든 정기예금"]
    with pytest.raises(ValueError):
        chat.add_product(DEPOSIT)


def test_unsuitable_kind_is_refused_with_the_reason(make):
    chat = make([turn("원하는 것"), conditions("목돈", 12, 30000000, "주식형")], [["F-001"]], [NONE])
    last = chat.say("3천만 원으로 주식형 펀드 넣어 줘요")[-1]
    assert last.text == ("주식형 상품은 고객님 투자성향(안정형)보다 위험해서 추천할 수 없습니다. "
                         "대신 다음 상품을 추천합니다. 궁금한 점은 바로 질문해 주세요.") and last.cards


def test_customer_without_a_diagnosis(make):
    chat = make(customer="C-D")
    assert "투자성향 진단" in chat.say("추천해 주세요")[-1].text and chat.shown == []


def test_talk_outside_the_consultation(make):
    assert make([turn("그 밖")]).say("오늘 날씨 어때요?")[-1].text == c.GUIDE


def test_unreadable_conditions_do_not_end_the_talk(make):
    chat = make([turn("원하는 것"), "not json", turn("원하는 것"), FULL], [["F-001"]], [NONE])
    assert chat.say("음")[-1].text == c.TRY_AGAIN
    assert chat.say("노후 자금 3천만 원 3년이요")[-1].cards


def test_refusal_that_names_a_new_wish_is_a_wish(make):
    """모델이 "아니요 그거 말고 채권형으로"를 거절로 읽어도, 새로 바라는 것이 있으면 다시 찾는다."""
    chat = recommended(make, [turn("싫어요"), conditions(kind="채권형"), conditions("노후 자금", 36, 30000000, "채권형")], [["F-002"]], [NONE])
    assert [card.product_id for card in chat.say("아니요 그거 말고 채권형으로 보여 주세요")[-1].cards] == ["F-002"]
    assert chat.result.conditions.product_type == "채권형"


def test_first_words_are_asked_back_even_if_read_as_just_recommend(make):
    chat = make([turn("그냥 추천"), conditions()])
    assert chat.say("괜찮은 펀드 하나 추천해 주세요")[-1].text == c.QUESTIONS["period_months"]


def test_protection_insurance_is_not_offered_for_money_to_grow(make):
    """건강보험은 돈을 맡겨 불리는 상품이 아니다. 보험을 찾는 고객에게만 후보에 넣는다. 찾는지는 고객의 말을 읽은 AI가 답한다."""
    chat = make([turn("원하는 것"), FULL, turn("원하는 것"), FULL], [["F-001"], ["F-001"]], [NONE, NONE])
    chat.add_product(Product(product_id="S-1", category="보험", product_type="저축보험", product_name="가상 저축보험", company="",
                             principal_protected=True, description="만기에 낸 보험료를 모두 돌려준다."))
    chat.say("노후 자금 3천만 원 3년이요")
    offered = chat.recommend_llm.calls[-1]["user"]
    assert "가상 새봄 든든 건강보험" not in offered and "가상 저축보험" in offered
    chat.say("병원비에 쓸 것도 같이 볼게요")   # "보험"이라는 글자가 없어도 된다
    assert "가상 새봄 든든 건강보험" in chat.recommend_llm.calls[-1]["user"]


# ---- 견주어 보여 주기 ----

def test_products_are_compared_when_shown(make):
    chat = recommended(make)
    last = chat.messages[-1]
    assert last.text == "다음 두 상품을 추천합니다. 위험등급은 같습니다. 어느 상품이 더 궁금하신가요?"
    first, second = last.cards
    assert (first.name, first.grade, first.fits) == (MMF, "위험 6등급", ["투자성향(안정형)에 맞는 위험등급"])
    assert [(line.text, line.source.text) for line in second.lines] == [("손해를 볼 수 있어요.", WHOLE_RISE)]


def test_the_riskier_product_comes_first(make):
    chat = make([turn("원하는 것"), FULL], [["F-003", "F-005"]], [NONE], customer="C-B")
    last = chat.say(WISH)[-1]
    assert [card.product_id for card in last.cards] == ["F-005", "F-003"] and "1번이 2번보다 더 위험합니다." in last.text


def test_products_that_meet_the_need_come_before_riskier_ones(make):
    chat = make([turn("원하는 것"), FULL], [["F-001", "D-1"]], [{"needs": ["원금 보장"]}, need("안 맞음"), need("맞음", "예금자보호법에 따라 1억 원까지 보호된다")])
    chat.add_product(DEPOSIT)
    assert [card.product_id for card in chat.say("원금 보장되는 걸로 노후 자금 3천만 원 3년이요")[-1].cards] == ["D-1", "F-001"]


def test_a_product_without_a_checked_sentence_still_says_what_it_is(make):
    """지어낸 근거를 댄 문장은 버린다. 그래도 카드가 비지 않게 상품 정보의 종류를 적는다."""
    chat = make([turn("원하는 것"), FULL], [["D-1"]], [NONE])
    chat.add_product(DEPOSIT)
    [card] = chat.say(WISH)[-1].cards
    assert [(line.text, line.source.text) for line in card.lines] == [("정기예금 상품입니다.", "종류: 정기예금")]
    entry = next(e for e in chat.log.entries if e.step == c.STEP_COMPARE)
    assert entry.detail["dropped"] == 1


def test_cautions_are_always_on_the_card_and_the_summary(make):
    chat = recommended(make)
    assert chat.shown[0].cautions == [NOT_PROTECTED, WHOLE_LOSS] and all(card.cautions[0] == NOT_PROTECTED for card in chat.shown)
    chat.choose("F-002")
    assert chat.say(WHEN)[-1].summary.cautions == [NOT_PROTECTED, WHOLE_RISE]


def test_cautions_are_looked_for_only_when_the_cards_are_shown_and_once_per_product(make):
    chat = make([turn("원하는 것"), FULL, turn("좋아요"), turn("원하는 것"), FULL], [["F-001"], ["F-001"]], [{"needs": ["원금 보장"]}, need("안 맞음"), NONE])
    chat.say("원금 보장되는 걸로 노후 자금 3천만 원 3년이요")
    assert chat.phase == "보여 줄까요" and chat.judge_llm.picked == 0   # 거절하면 헛일이 된다
    chat.say("네 보여 주세요")
    assert chat.shown[0].cautions == [NOT_PROTECTED, WHOLE_LOSS] and chat.judge_llm.picked == 1
    chat.say("다시 찾아 주세요")
    assert chat.shown[0].cautions == [NOT_PROTECTED, WHOLE_LOSS] and chat.judge_llm.picked == 1


def test_what_was_cautioned_is_kept_in_the_log(make):
    chat = recommended(make)
    entries = [e for e in chat.log.entries if e.step == c.STEP_CAUTION]
    assert [e.detail["product_id"] for e in entries] == ["F-001", "F-002"] and entries[0].detail["cautions"] == [NOT_PROTECTED, WHOLE_LOSS]


# ---- 이어지는 대화 ----

def test_an_answer_shows_where_it_came_from(make):
    chat = recommended(make, [turn("상품 질문", 1)], guide=[told((1, "환매수수료는 없어요.", FEE), (1, "총보수는 0.15%예요.", FEE))])
    [answer] = chat.say("첫 번째 거 수수료 있어요?")
    assert answer.text == "환매수수료는 없어요. 총보수는 0.15%예요."
    assert [(s.label, s.text) for s in answer.sources] == [("1번 상품 설명", FEE + ".")]   # 같은 근거는 한 번만


def test_past_returns_never_go_out_alone(make):
    """지난 수익률을 근거로 말하면 앞날을 약속하는 것이 아니라고 코드가 붙인다."""
    chat = recommended(make, [turn("상품 질문", 1)] * 2, guide=[told((1, "6개월 동안 5.1% 올랐어요.", "지난 수익률: 5.1% (기준 6개월)")), told((1, "환매수수료는 없어요.", FEE))])
    chat.products = [p.model_copy(update={"details": {"지난 수익률": "5.1% (기준 6개월)"}}) if p.product_id == "F-001" else p for p in chat.products]
    assert chat.say("1번 수익률은 어땠어요?")[-1].text == "6개월 동안 5.1% 올랐어요. 지난 수익률이며, 앞으로의 수익을 뜻하지 않습니다."
    assert chat.say("1번 수수료는요?")[-1].text == "환매수수료는 없어요."


@pytest.mark.parametrize("returns, noted", [("5.1% (기준 6개월)", True), ("해당사항 없음", False)])
def test_past_returns_keep_the_note_when_the_ground_is_joined(make, returns, noted):
    """보수와 지난 수익률을 한 문장으로 말하고 근거를 이어 붙이면, 지난 수익률이 근거의 맨 앞에 오지 않는다. 보수의 숫자를 수익률로 세지도 않는다."""
    chat = recommended(make, [turn("상품 질문", 1)], guide=[told((1, "총보수와 지난 수익률입니다.", f"{FEE}\n지난 수익률: {returns}"))])
    chat.products = [p.model_copy(update={"details": {"지난 수익률": returns}}) if p.product_id == "F-001" else p for p in chat.products]
    answer = chat.say("1번 수수료와 수익률은요?")[-1].text
    assert answer.startswith("총보수와 지난 수익률입니다.") and (c.NOT_PROMISED in answer) == noted


def test_a_fund_without_past_returns_needs_no_such_words(make):
    chat = recommended(make, [turn("상품 질문", 1)], guide=[told((1, "아직 수익률이 없어요.", "지난 수익률: 해당사항 없음"))])
    chat.products = [p.model_copy(update={"details": {"지난 수익률": "해당사항 없음"}}) if p.product_id == "F-001" else p for p in chat.products]
    assert chat.say("1번 수익률은 어땠어요?")[-1].text == "아직 수익률이 없어요."


def test_the_whole_talk_goes_to_the_model(make):
    chat = recommended(make, [turn("상품 질문", 1), turn("상품 질문")], guide=[told((1, "환매수수료는 없어요.", FEE)), told((2, "2번도 없어요.", "총보수는 연 0.22%이며 환매수수료는 없다"))])
    chat.say("1번 수수료 있어요?")
    assert chat.say("그럼 다른 건요?")[-1].text == "2번도 없어요."
    seen = chat.explain_llm.calls[-1]["user"]
    assert "고객: 1번 수수료 있어요?" in seen and "AI: 환매수수료는 없어요." in seen and seen.count("그럼 다른 건요?") == 1


def test_only_grounded_sentences_reach_the_customer(make):
    chat, seen = recommended(make, [turn("상품 질문", 1)], guide=[told((1, "원금은 걱정 없어요.", "원금을 보장하는 상품이다"), (1, "환매수수료는 없어요.", FEE))]), []
    [answer] = chat.say("1번은 원금 걱정 없어요?", on_step=seen.append)
    assert answer.text == "환매수수료는 없어요." and [(e.step, e.detail["dropped"]) for e in seen] == [(c.STEP_ANSWER, 1)]


def test_when_nothing_is_left_it_says_it_could_not_check(make):
    chat = recommended(make, [turn("상품 질문"), turn("상품 질문")], guide=[told((1, "걱정 없어요.", "없는 구절을 지어냈다")), "not json"])
    assert chat.say("괜찮은 거죠?")[-1].text == c.NOT_CHECKED and chat.say("괜찮은 거죠?")[-1].text == c.NOT_CHECKED
    assert chat.to_ask == []   # 확인하지 못한 것과 상품 정보에 없는 것은 다르다


def test_what_is_not_written_is_kept_for_the_seller(make):
    none = told(where="없음")
    chat = recommended(make, [turn("상품 질문")] * 2 + [turn("원하는 것"), FULL], [["F-001"]], [NONE], [none, none])
    assert chat.say("세금은 얼마예요?")[-1].text == "상품 설명에 없는 내용입니다. 금융회사에 확인할 목록에 추가하겠습니다."
    chat.say("세금은 얼마예요?")
    assert chat.to_ask == ["세금은 얼마예요?"]   # 고객의 말 그대로, 같은 말은 한 번만
    chat.say("다시 찾아 주세요")
    assert chat.to_ask == []   # 앞의 상품을 두고 물은 것이다


@pytest.mark.parametrize("where, words", [
    ("답할 수 없음", "답변하기 어려운 질문입니다. 상품 설명에 있는 내용만 안내할 수 있습니다."),
    ("어느 상품인지 모름", c.WHICH_PRODUCT),
    ("추천한 까닭", "1번: 투자성향(안정형)에 맞는 위험등급. 2번: 투자성향(안정형)에 맞는 위험등급. "
                 "조건에 맞는 상품 가운데 AI가 선정했습니다. 더 자세한 이유는 안내하기 어렵습니다."),
])
def test_answers_the_code_writes(make, where, words):
    chat = recommended(make, [turn("상품 질문")], guide=[told(where=where)])
    [answer] = chat.say("왜요?")
    assert answer.text == words and answer.sources == [] and chat.to_ask == []


# ---- 상품 자료 밖의 금융 상식 ----

MANAGER = "펀드 매니저는 여러 사람의 돈을 모아 대신 투자하는 전문가입니다."


@pytest.mark.parametrize("told_first", [told(where="금융 상식"), told(where="답할 수 없음"), told(where="없음")])
def test_general_knowledge_is_answered_and_marked(make, told_first):
    """전에는 "지금은 확인하지 못했습니다"나 "답변하기 어려운 질문입니다"로 끝났다."""
    chat, seen = recommended(make, [turn("상품 질문")], guide=[told_first]), []
    chat.explain_llm.knows = MANAGER
    [answer] = chat.say("펀드 매니저가 뭐예요?", on_step=seen.append)
    assert answer.text == f"{MANAGER} 일반적인 금융 상식이며, 특정 상품의 정보는 아닙니다."
    assert answer.sources == [] and chat.to_ask == []
    assert [e.result for e in seen] == [told_first["where"], "일반 상식"]
    assert FEE not in chat.explain_llm.general   # 상품 글을 보여 주지 않으므로 상품 이야기를 섞지 못한다


LIMIT = "예금은 1인당 1억원까지 보호합니다."
IN_LAW = {"kind": "제도", "query": "예금자보호 한도"}


def looking_up(make, *guide):
    chat = recommended(make, [turn("상품 질문")], guide=[told(where="금융 상식"), *guide])
    chat.search, chat.explain_llm.knows = lambda query: [Page(title="예금보호", url="https://fsc.go.kr/1", text=LIMIT)], "5,000만 원까지 보호합니다."
    return chat


def test_what_the_law_sets_is_looked_up(make):
    chat = looking_up(make, IN_LAW, {"found": "있다", "sentences": [{"page": 1, "quote": LIMIT, "text": LIMIT}]})
    seen = []
    [answer] = chat.say("예금은 얼마까지 보호돼요?", on_step=seen.append)
    assert answer.text == f"{LIMIT} 일반적인 금융 상식이며, 특정 상품의 정보는 아닙니다." and seen[-1].result == "공공기관 글"
    assert [(s.text, s.url) for s in answer.sources] == [(LIMIT, "https://fsc.go.kr/1")]


def test_a_word_heard_as_a_product_name_is_explained_and_forgotten(make):
    """"TDF가 무슨 뜻이에요?"를 상품 이름으로 듣고 "지금은 확인하지 못했습니다"로 끝났다. 물은 상품으로 남겨 두면 다음 "그걸로 할게요"가 막힌다."""
    chat = recommended(make, [named(STOCK)], guide=[told(where="금융 상식")])
    chat.explain_llm.knows = "주식형은 주식에 주로 투자하는 펀드입니다."
    assert chat.say("주식형이 무슨 뜻이에요?")[-1].text.startswith("주식형은") and chat.other is None


def test_the_same_page_is_shown_once_when_one_part_holds_the_other(make):
    whole = f"{LIMIT} 펀드는 보호되지 않습니다"
    chat = looking_up(make, IN_LAW, {"found": "있다", "sentences": []})
    lines = [Line(text=t, source=Source(label="예금보호", text=t, url="https://fsc.go.kr/1")) for t in (LIMIT, whole)]
    assert [s.text for s in chat._sources(Answer(where="일반 상식", lines=lines))] == [whole]


def test_a_number_from_memory_is_not_said_when_nothing_was_found(make):
    """AI가 기억하는 한도는 옛것일 수 있다. 찾지 못했으면 기억으로 답하지 않는다."""
    chat = looking_up(make, IN_LAW, {"found": "없다", "sentences": []})
    chat.explain_llm.thinks = "네, 5,000만 원이 맞습니다."   # 고객이 말한 숫자는 의견의 숫자 검사를 지나간다
    assert chat.say("예금은 5,000만 원까지 보호되는 거 맞죠?")[-1].text == c.NOT_CONFIRMED and not hasattr(chat.explain_llm, "general") and not hasattr(chat.explain_llm, "free")


def test_words_and_reasons_are_answered_without_searching(make):
    chat = looking_up(make, {"kind": "상식", "query": ""})
    chat.explain_llm.knows = MANAGER
    [answer] = chat.say("펀드 매니저가 뭐예요?")
    assert answer.text.startswith(MANAGER) and answer.sources == []


def test_product_facts_are_never_filled_in_from_general_knowledge(make):
    """상품에 대한 말은 전처럼 근거가 있어야 나간다."""
    chat = recommended(make, [turn("상품 질문")], guide=[told((1, "수수료는 0%예요.", "없는 구절을 지어냈다"))])
    chat.explain_llm.knows = "보통 수수료는 연 1%쯤입니다."
    assert chat.say("1번 수수료 얼마예요?")[-1].text == c.NOT_CHECKED
    assert not hasattr(chat.explain_llm, "general")


def test_a_product_fact_that_is_not_written_still_goes_to_the_seller(make):
    """자료에 없는 것 가운데 상식도 아닌 것은 전처럼 금융회사에 물어볼 목록에 적는다."""
    chat = recommended(make, [turn("상품 질문")], guide=[told(where="없음")])
    assert chat.say("펀드 매니저가 누구예요?")[-1].text == c.NOT_WRITTEN and chat.to_ask == ["펀드 매니저가 누구예요?"]


def test_the_next_words_are_read_after_the_talk_not_after_the_general_answer(make):
    """"펀드 매니저가 뭐예요?" 바로 뒤의 "누구예요?"를 상담과 관계없는 말로 들었다. 상식을 끼워 물어도 하던 상담이 이어진다."""
    chat = recommended(make, [turn("상품 질문")] * 2, guide=[told(where="금융 상식"), told(where="없음")])
    before = chat.messages[-1].text
    chat.explain_llm.knows = MANAGER
    chat.say("펀드 매니저가 뭐예요?")
    chat.explain_llm.knows = ""
    chat.say("펀드 매니저가 누구예요?")
    seen = chat.llm.calls[-1]["user"]
    assert f"바로 앞에 한 말: {before}" in seen and MANAGER not in seen


def test_what_is_asked_about_a_numbered_product_goes_to_the_seller(make):
    """검토에서 찾음: "1번은 중간에 해지하면 손해예요?"에 상식으로 답하면, 자료에 없다는 말과 물어볼 목록이 빠진다."""
    chat = recommended(make, [turn("상품 질문", 1)], guide=[told(where="없음")])
    chat.explain_llm.knows = "중간에 해지하면 손해를 볼 수 있습니다."
    assert chat.say("1번은 중간에 해지하면 손해예요?")[-1].text == c.NOT_WRITTEN and len(chat.to_ask) == 1


@pytest.mark.parametrize("where", ["금융 상식", "답할 수 없음"])
def test_what_is_asked_about_a_numbered_product_is_not_answered_with_general_knowledge(make, where):
    """신협 예금인 2번을 두고 "2번도 예금보험공사가 지켜 줘요?"라고 물었는데, 펀드라서 보호되지 않는다고 답했다."""
    chat = recommended(make, [turn("상품 질문", 2)], guide=[told(where=where)])
    chat.explain_llm.knows, chat.explain_llm.thinks = "펀드는 보호되지 않습니다.", "2번은 상품 정보에 보호 여부가 적혀 있지 않습니다."
    assert chat.say("2번도 예금보험공사가 지켜 줘요?")[-1].text.startswith("2번은 상품 정보에") and not hasattr(chat.explain_llm, "general")


def test_general_knowledge_is_not_read_as_product_data_later(make):
    """상식으로 답한 말이 앞 대화에 남으면, 다음 물음에서 AI가 그 말을 근거로 대다가 "확인하지 못했습니다"가 나갔다."""
    chat = recommended(make, [turn("상품 질문")] * 3, guide=[told(where="금융 상식"), told((1, "환매수수료는 없어요.", FEE)), told(where="없음")])
    chat.explain_llm.knows = MANAGER
    chat.say("펀드 매니저가 뭐예요?")
    chat.say("1번 수수료 있어요?")
    chat.explain_llm.knows = ""
    chat.say("펀드 매니저가 누구예요?")
    seen = chat.explain_llm.calls[-1]["user"]
    assert MANAGER not in seen and "펀드 매니저가 뭐예요?" not in seen
    assert "고객: 1번 수수료 있어요?" in seen and "AI: 환매수수료는 없어요." in seen


def test_general_knowledge_can_be_asked_before_any_recommendation(make):
    chat = make([turn("상품 질문"), named("모자형 펀드"), {"numbers": []}])
    chat.explain_llm.knows = MANAGER
    for question in ("펀드 매니저가 뭐예요?", "모자형 펀드가 뭐예요?"):   # 낱말을 상품 이름으로 들을 때가 있다
        assert chat.say(question)[-1].text.startswith(MANAGER)


# ---- 거절하는 대신 AI가 직접 답하기 ----

THINKS = "안정성을 중요하게 보시면 2번이 더 맞습니다."
OPINION = f"{THINKS} AI의 의견입니다. 상품 설명을 함께 확인하세요."


@pytest.mark.parametrize("told_first", [told(where="답할 수 없음"), told((1, "2번이 최고예요.", "없는 구절을 지어냈다")), told(where="금융 상식"), "not json"])
def test_it_answers_instead_of_refusing(make, told_first):
    """전에는 "둘 중에 뭐가 좋아?"가 "답변하기 어려운 질문입니다"로 끝났다."""
    chat, seen = recommended(make, [turn("상품 질문")], guide=[told_first]), []
    chat.explain_llm.thinks = THINKS
    [answer] = chat.say("둘 중에 뭐가 좋아?", on_step=seen.append)
    assert answer.text == OPINION and [e.result for e in seen][-1] == "AI 의견"
    assert "안정형" in chat.explain_llm.free and "번 상품" in chat.explain_llm.free and f"고객: {WISH}" in chat.explain_llm.free


def test_changing_the_wish_after_nothing_was_found(make):
    """예금이 없다고 한 뒤 "그럼 채권형 펀드로 해 주세요"를 고르는 말로 읽어, "아직 추천한 상품이 없습니다"로 막혔다."""
    chat = make([turn("원하는 것"), FULL, turn("고름"), {"product_type": "채권형"}, {**FULL, "product_type": "채권형"}], [["F-001"], ["F-002"]],
                [{"needs": ["예금"]}, need("안 맞음"), NONE])
    assert chat.say("노후 자금 3천만 원 3년 예금으로요")[-1].text.startswith("'예금' 조건에 맞는 상품은 찾지 못했습니다.")
    assert [card.product_id for card in chat.say("그럼 채권형 펀드로 해 주세요")[-1].cards] == ["F-002"]


def test_why_after_an_opinion_explains_the_opinion(make):
    """"2번이 더 맞습니다"에 "왜요?"라고 하면 의견의 까닭이 아니라 처음에 두 상품을 추천한 까닭이 나왔다."""
    chat = recommended(make, [turn("상품 질문")] * 3, guide=[told(where="답할 수 없음"), told(where="추천한 까닭"), told((1, "환매수수료는 없어요.", FEE)), told(where="추천한 까닭")])
    chat.explain_llm.thinks = THINKS
    chat.say("둘 중에 뭐가 좋아?")
    assert chat.say("왜요?")[-1].text == OPINION
    chat = recommended(make, [turn("상품 질문")], guide=[told(where="추천한 까닭")])
    chat.explain_llm.thinks = THINKS
    assert chat.say("왜 이 상품을 추천했어요?")[-1].text.endswith(c.WHY_THESE)


def test_the_reply_buttons_stay_after_an_opinion(make):
    """금액을 물은 뒤 "둘 중에 뭐가 좋아?"라고 하면 금액 버튼이 사라졌다."""
    chat = make([turn("원하는 것"), {}, turn("상품 질문")])
    chat.explain_llm.thinks = "아직 추천한 상품이 없습니다."
    chat.say("추천해 주세요")
    before = chat.suggestions()
    [answer] = chat.say("둘 중에 뭐가 좋아?")
    assert answer.text.endswith(c.OPINION) and before == chat.suggestions() != c.FIRST_WORDS


def test_small_talk_gets_an_answer_without_the_note(make):
    chat = make([turn("그 밖"), turn("상품 질문"), named("없는 상품"), {"numbers": []}])
    chat.explain_llm.thinks = "안녕하세요. 무엇을 도와드릴까요?"
    assert chat.say("안녕")[-1].text == "안녕하세요. 무엇을 도와드릴까요?"
    assert chat.say("뭐가 좋아요?")[-1].text.startswith("안녕하세요.") and chat.say("없는 상품 어때요?")[-1].text.startswith("안녕하세요.")   # 추천하기 전에도 답한다


def test_an_opinion_is_not_read_as_product_data_later(make):
    chat = recommended(make, [turn("상품 질문")] * 2, guide=[told(where="답할 수 없음"), told((1, "환매수수료는 없어요.", FEE))])
    chat.explain_llm.thinks = THINKS
    chat.say("둘 중에 뭐가 좋아?")
    chat.say("1번 수수료 있어요?")
    assert THINKS not in chat.explain_llm.calls[-1]["user"]
    assert f"바로 앞에 한 말: {OPINION}" in chat.llm.calls[-1]["user"]   # "그럼 그걸로 할게요"의 그것을 알아듣는다


# ---- 추천하지 않은 상품을 이름으로 묻기 ----

STOCK = NAMES["F-008"]


def named(name, kind="상품 질문"):
    return {"kind": kind, "product_number": None, "product_name": name}


def test_a_product_that_was_not_recommended_is_found_and_read_alone(make):
    """안정형 고객이 주식형을 물었다. 추천할 수 없다고 먼저 말하고, 그 상품의 자료만 읽고 답한다."""
    chat = recommended(make, [named(STOCK)], guide=[told((1, "1번은 원금이 보장되지 않아요. 1번 상품은 주식에 투자해요.", "원금 보장 여부: 보장 아님"))])
    [answer] = chat.say(f"{STOCK}는 원금 보장?")
    assert answer.text == (f"'{STOCK}' 상품은 고객님 투자성향(안정형)보다 위험해서 추천할 수 없는 상품입니다. 궁금하신 내용만 안내합니다. "
                           "이 상품은 원금이 보장되지 않아요. 이 상품은 주식에 투자해요.")
    assert [(s.label, s.text) for s in answer.sources] == [("상품 정보", "원금 보장 여부: 보장 아님")]
    seen = chat.explain_llm.calls[-1]["user"]
    assert "고객이 묻는 상품은 1번 상품이다. 추천한 상품이 아니다. 고객의 투자성향보다 위험해서 추천할 수 없다." in seen   # 모르면 잘 맞는다고 말할 수 있다
    assert STOCK in seen and MMF not in seen and [card.product_id for card in chat.shown] == ["F-001", "F-002"]


def test_a_suitable_one_only_says_it_was_not_recommended(make):
    chat = recommended(make, [named(NAMES["F-003"])] * 2, guide=[told((1, "환매수수료를 내야 해요.", "원금 보장 여부: 보장 아님"))] * 2)
    chat.customer = chat.customer.model_copy(update={"risk_type": "공격투자형"})
    first, again = chat.say("그 상품은요?")[-1].text, chat.say("또 물을게요")[-1].text
    assert first == f"'{NAMES['F-003']}' 상품은 추천한 상품이 아닙니다. 자료에 있는 내용만 안내합니다. 환매수수료를 내야 해요."
    assert again == f"'{NAMES['F-003']}' 상품에 대한 답변입니다. 환매수수료를 내야 해요."   # 다른 상품으로 잘못 들었으면 고객이 알아챌 수 있다


def test_the_other_product_is_remembered_until_the_talk_moves_on(make):
    chat = recommended(make, [named(STOCK), turn("상품 질문", 1), turn("상품 질문")], guide=[told(where="없음"), told((1, "환매수수료는 없어요.", FEE)), told(where="없음")])
    assert chat.say(f"{STOCK} 세금은요?")[-1].text.endswith(c.NOT_WRITTEN) and chat.to_ask == [f"{STOCK} 세금은요? ({STOCK})"]
    assert chat.other == "F-008" and TalkState.model_validate_json(chat.state().model_dump_json()).other == "F-008"
    chat.say("1번 수수료는요?")
    assert chat.other is None and f"바로 앞에서 물은 다른 상품: {STOCK}" in chat.llm.calls[-1]["user"]
    chat.say("세금은요?")
    assert "바로 앞에서 물은 다른 상품" not in chat.llm.calls[-1]["user"]


def test_a_shown_product_said_by_name_is_answered_as_before(make):
    chat = recommended(make, [named(MMF)], guide=[told((1, "환매수수료는 없어요.", FEE))])
    assert chat.say(f"{MMF} 수수료 있어요?")[-1].text == "환매수수료는 없어요." and chat.other is None
    assert BOND in chat.explain_llm.calls[-1]["user"]


def test_it_asks_back_when_the_name_is_not_clear(make):
    chat = recommended(make, [named("가상 펀드"), {"numbers": [1, 2]}, named("한빛 우주"), {"numbers": []}])
    several, none = chat.say("가상 펀드는요?")[-1].text, chat.say("한빛 우주는요?")[-1].text
    assert several.startswith("어느 상품인지 이름을 조금 더 알려 주세요. ") and several.count("'") == 4
    assert none == "말씀하신 이름의 상품은 찾지 못했습니다. 상품 이름을 조금 더 자세히 알려 주세요."


def test_a_product_can_be_asked_by_name_before_any_recommendation(make):
    chat = make([named(STOCK), turn("상품 질문")], guide=[told((1, "원금이 보장되지 않아요.", "원금 보장 여부: 보장 아님"))])
    assert chat.say(f"{STOCK} 원금 보장돼요?")[-1].text.endswith("원금이 보장되지 않아요.")
    assert chat.say("다른 건요?")[-1].text == c.NOTHING_SHOWN


def test_only_a_recommended_product_can_be_chosen(make):
    chat = recommended(make, [named(STOCK, "고름")])
    assert chat.say(f"{STOCK}로 할게요")[-1].text == c.ONLY_SHOWN and chat.quiz is None


def test_the_warning_goes_with_every_answer_about_a_risky_product(make):
    chat = recommended(make, [named(STOCK)] * 2, guide=[told((1, "주식에 투자해요.", "종류: 주식형"))] * 2)
    chat.say(f"{STOCK}는요?")
    assert chat.say("저한테 맞아요?")[-1].text == f"'{STOCK}' 상품은 고객님 투자성향보다 위험해서 추천할 수 없습니다. 주식에 투자해요."


def test_a_security_without_a_grade_is_not_called_too_risky(make):
    chat = recommended(make, [named("등급 없는 펀드")], guide=[told((1, "채권형이에요.", "종류: 채권형"))])
    chat.customer = chat.customer.model_copy(update={"risk_type": "공격투자형"})
    chat.products.append(Product(product_id="NG", category="증권", product_type="채권형", product_name="등급 없는 펀드", company="", description="국채에 투자한다."))
    assert chat.say("등급 없는 펀드는요?")[-1].text.startswith("'등급 없는 펀드' 상품은 위험등급 정보가 없어서 추천할 수 없는 상품입니다.")


def one_recommended(make, talk, guide=()):
    """F-001만 추천받은 상태의 대화."""
    chat = make([turn("원하는 것"), FULL, *talk], [["F-001"]], [NONE], guide)
    chat.say(WISH)
    return chat


def test_choosing_it_after_another_product_is_not_choosing_the_recommended_one(make):
    """추천이 하나뿐이어도 "그걸로 할게요"의 그것은 방금 물은 다른 상품일 수 있다."""
    about = told((1, "주식에 투자해요.", "종류: 주식형"))
    chat = one_recommended(make, [named(STOCK), turn("고름")], [about])
    chat.say(f"{STOCK}는요?")
    assert chat.say("그걸로 할게요")[-1].text == c.ONLY_SHOWN and chat.quiz is None
    chat = one_recommended(make, [{"kind": "고름", "product_number": 1, "product_name": STOCK}])
    assert chat.say(f"{STOCK}로 할게요")[-1].text == c.ONLY_SHOWN and chat.quiz is None


def test_a_recommended_product_can_be_chosen_by_its_name(make):
    chat = recommended(make, [named(BOND, "고름")])
    assert chat.say(f"{BOND}로 할게요")[-1].options and chat.quiz.product_id == "F-002"


def test_the_question_before_choosing_says_which_product_it_is_about(make):
    """이해 확인 중에 다른 상품을 물으면 "이 상품"이 둘이 된다."""
    chat = recommended(make, [turn("고름", 2), named(STOCK)], guide=[{"choice": "없음"}, told((1, "주식에 투자해요.", "종류: 주식형"))])
    chat.say("2번으로 할게요")
    answer, again = chat.say(f"{STOCK}는 어디에 투자해요?")
    assert "주식에 투자해요." in answer.text and again.text.startswith(f"'{BOND}' 상품에 대한 질문입니다. {c.PICK_ONE}") and again.options


def test_the_other_product_is_forgotten_after_choosing_or_showing_again(make):
    chat = recommended(make, [named(STOCK), turn("고름", 1)], guide=[told((1, "주식에 투자해요.", "종류: 주식형"))])
    chat.say(f"{STOCK}는요?")
    chat.say("1번으로 할게요")
    assert chat.other is None
    chat.other = "F-008"
    chat._show(chat.shown, None)
    assert chat.other is None


def test_a_recommended_class_comes_before_its_sister_with_a_shorter_name(make):
    """판매 방식만 다른 같은 펀드가 목록에 있어도, 줄여 말한 이름은 추천한 상품으로 듣는다."""
    chat = recommended(make, [named("한빛 단기국공채"), {"numbers": [1]}], guide=[told((2, "2번은 채권에 투자해요.", "종류: 채권형"))])
    sister = next(p for p in chat.products if p.product_id == "F-002").model_copy(update={"product_id": "SIS", "product_name": f"{BOND} A"})
    chat.products.insert(0, sister)
    assert chat.say("한빛 단기국공채는 어디에 투자해요?")[-1].text == "2번은 채권에 투자해요." and chat.other is None


def test_the_question_is_kept_while_asking_which_product(make):
    chat = recommended(make, [named("가상 펀드"), {"numbers": [1, 2]}, named(STOCK)], guide=[told(where="없음")])
    chat.say("가상 펀드는 중간에 뺄 수 있어요?")
    chat.say(f"{STOCK}요")
    assert f"가상 펀드는 중간에 뺄 수 있어요? {STOCK}요" in chat.explain_llm.calls[-1]["user"]
    assert chat.to_ask == [f"가상 펀드는 중간에 뺄 수 있어요? {STOCK}요 ({STOCK})"]


def test_an_unreadable_name_changes_nothing(make):
    chat = recommended(make, [named("가상 펀드"), "not json", named("가상 펀드", "고름"), "not json"])
    chat.to_ask, before = ["세금은요?"], [card.product_id for card in chat.shown]
    assert chat.say("가상 펀드는요?")[-1].text == c.NOT_CHECKED and chat.say("가상 펀드로 할게요")[-1].text == c.TRY_AGAIN
    assert chat.to_ask == ["세금은요?"] and [card.product_id for card in chat.shown] == before


def test_what_is_not_written_about_another_product_goes_into_the_summary(make):
    chat = recommended(make, [turn("고름", 1), named(STOCK)], guide=[told(where="없음")])
    chat.say("1번으로 할게요")
    chat.say(chat.quiz.answer)
    last = chat.say(f"{STOCK} 세금은요?")[-1]
    assert last.summary.to_ask == [f"{STOCK} 세금은요? ({STOCK})"]


def test_a_saved_talk_goes_on_when_the_other_product_is_gone(make):
    chat = recommended(make, [turn("상품 질문", 1)], guide=[told((1, "환매수수료는 없어요.", FEE))])
    chat.other = "없어진 상품"
    assert chat.say("1번 수수료는요?")[-1].text == "환매수수료는 없어요." and chat.other is None


def test_answers_about_another_product_are_logged_with_its_number(make):
    chat = recommended(make, [named(STOCK)] * 2, guide=[told(where="답할 수 없음"), "not json"])
    assert chat.say(f"{STOCK} 오를까요?")[-1].text.endswith(c.CANNOT_ANSWER) and chat.say("그래도요?")[-1].text.endswith(c.NOT_CHECKED)
    assert [e.detail["product_id"] for e in chat.log.entries if e.step == c.STEP_ANSWER] == ["F-008", "F-008"]


def test_choosing_a_kind_is_a_wish_not_a_product(make):
    """"그냥 예금으로 할래요"의 예금은 상품 이름이 아니다."""
    chat = recommended(make, [named("예금", "고름"), conditions("노후 자금", 36, 30000000)], [["F-002"]], [NONE])
    assert chat.say("그냥 예금으로 할래요")[-1].cards[0].product_id == "F-002"


# ---- 이해 확인과 상담 요약 ----

def test_the_talk_of_the_design_from_start_to_end(make):
    """설계 3장의 대화."""
    chat = recommended(make, [turn("상품 질문", 2), turn("상품 질문"), turn("고름", 2)],
                       guide=[told((2, "금리가 오르면 손해를 볼 수 있어요.", RISE)), told(where="없음")])
    chat.say("2번 자세히 알려 주세요")
    chat.say("세금은요?")
    [asked] = chat.say("2번으로 할게요")
    assert asked.text == f"선택하기 전에 한 가지만 확인하겠습니다. {q.ASK_WHEN}" and asked.options == [WHEN, q.NO_LOSS, q.UNSURE] and asked.summary is None
    assert chat.suggestions() == []   # 보기는 말풍선 안에 있다
    [last] = chat.say(WHEN)
    assert last.text == f"맞습니다. {WHEN} 손실이 발생할 수 있습니다. 상담 내용을 정리했습니다. 핀세이프에서는 가입할 수 없습니다."
    assert [s.text for s in last.sources] == [WHOLE_RISE]
    assert (last.summary.name, last.summary.grade, last.summary.understood, last.summary.to_ask) == (BOND, "위험 6등급", "확인함", ["세금은요?"])
    assert last.summary.note == "손실이 발생할 수 있는 경우를 확인했습니다."
    assert [(e.step, e.result) for e in chat.log.entries][-3:] == [("이해 확인", "확인함"), ("고객 선택", BOND), ("고객 승인", "승인")]
    assert chat.state().messages[-1].summary == last.summary   # 지난 상담에서도 볼 수 있다


@pytest.mark.parametrize("wrong", [q.NO_LOSS, q.UNSURE])
def test_a_wrong_answer_is_explained_and_asked_once_more(make, wrong):
    chat = recommended(make)
    chat.choose("F-002")
    [again] = chat.say(wrong)
    assert again.text == f"{WHEN} 손실이 발생할 수 있습니다. 상품 설명을 확인하고 다시 답해 주세요. {q.ASK_WHEN}"
    assert [s.text for s in again.sources] == [WHOLE_RISE] and set(again.options) == {WHEN, q.NO_LOSS, q.UNSURE}
    assert chat.say(WHEN)[-1].summary.understood == "확인함"


def test_a_second_wrong_answer_does_not_stop_the_customer(make):
    chat = recommended(make)
    chat.choose("F-002")
    chat.say(q.UNSURE)
    last = chat.say(q.NO_LOSS)[-1]
    assert last.summary.note == "손실이 발생할 수 있는 경우를 아직 확인하지 못했습니다. 가입하기 전에 금융회사에서 설명을 다시 들으세요."
    assert last.summary.understood == "확인 못 함" and last.text == f"{WHEN} 손실이 발생할 수 있습니다. 상담 내용을 정리했습니다. 핀세이프에서는 가입할 수 없습니다."


def test_a_spoken_answer_is_read_by_the_model(make):
    chat = recommended(make, [turn("상품 질문")], guide=[{"choice": "가"}])
    chat.choose("F-002")
    assert chat.say("이자율이 뛰면 손해겠죠")[-1].summary.understood == "확인함"
    assert chat.explain_llm.calls[-1]["system"] == CHOICE_SYSTEM_PROMPT


def test_a_question_in_the_middle_is_answered_and_then_asked_again(make):
    chat = recommended(make, [turn("상품 질문", 2)], guide=[{"choice": "없음"}, told((2, "환매수수료는 없어요.", "총보수는 연 0.22%이며 환매수수료는 없다"))])
    chat.choose("F-002")
    answer, again = chat.say("수수료는 있어요?")
    assert answer.text == "환매수수료는 없어요." and again.options and q.ASK_WHEN in again.text
    chat.say(q.UNSURE)
    assert chat.say(WHEN)[-1].summary.understood == "확인함"   # 물어본 것은 틀린 것으로 세지 않았다


def test_changing_to_another_product_starts_over(make):
    chat = recommended(make, [turn("고름", 1)])
    chat.choose("F-002")
    [asked] = chat.say("아니다 1번으로 할게요")
    assert asked.text.endswith(q.ASK_PRINCIPAL) and chat.say(q.NOT_KEPT)[-1].summary.product_id == "F-001"


def test_pressing_a_protected_product_drops_the_question_of_the_other(make):
    """검토에서 찾음: 앞서 버린 상품의 질문이 남아, 요약을 받은 뒤에도 보기를 고르라고 했다."""
    chat = make([turn("원하는 것"), FULL, turn("그 밖")], [["F-001", "D-1"]], [NONE])
    chat.add_product(DEPOSIT)
    chat.say(WISH)
    chat.choose("F-001")
    assert chat.choose("D-1")[-1].summary.product_id == "D-1" and chat.quiz is None
    assert chat.say("고마워요")[-1].text == c.GUIDE


def test_a_product_number_is_not_taken_for_an_option_number(make):
    """검토에서 찾음: 1번을 묻는 중에 "2번으로 할게요"라고 하면 두 번째 보기로 읽힐 수 있었다."""
    chat = recommended(make, [turn("고름", 2)], guide=[{"choice": "나"}])
    chat.choose("F-001")
    [asked] = chat.say("2번으로 할게요")
    assert asked.options and asked.summary is None and chat.quiz.product_id == "F-002"
    assert len(chat.explain_llm.responses) == 1   # 다른 상품을 고른 말이면 보기인지 묻지도 않는다


def test_a_new_wish_leaves_the_question(make):
    chat = recommended(make, [turn("원하는 것"), FULL], [["F-001"]], [NONE], [{"choice": "없음"}])
    chat.choose("F-002")
    assert chat.say("다른 상품으로 다시 찾아 주세요")[-1].cards and chat.suggestions() != []


def test_no_thanks_leaves_the_question(make):
    chat = recommended(make, [turn("싫어요"), conditions()], guide=[{"choice": "없음"}])
    chat.choose("F-002")
    assert chat.say("그만할래요")[-1].text == c.NO_THANKS and chat.quiz is None


def test_words_that_answer_nothing_bring_the_options_back(make):
    chat = recommended(make, [turn("그 밖")], guide=[{"choice": "없음"}])
    chat.choose("F-002")
    [again] = chat.say("안녕하세요")
    assert again.text == f"{c.PICK_ONE} {q.ASK_WHEN}" and again.options == [WHEN, q.NO_LOSS, q.UNSURE] and chat.quiz.tries == 0


def test_the_summary_says_only_what_was_really_asked(make):
    """원금이 보장되는지만 물었으면, 언제 손해를 보는지 안다고 적지 않는다."""
    chat = recommended(make)
    chat.choose("F-001")
    assert chat.say(q.NOT_KEPT)[-1].summary.note == "원금을 잃을 수 있다는 점을 확인했습니다."


def test_what_is_asked_after_the_summary_is_added_to_it(make):
    """검토에서 찾음: 요약이 나온 뒤에는 "적어 둘게요"라고만 하고 어디에도 나오지 않았다."""
    chat = recommended(make, [turn("상품 질문")] * 2, guide=[told(where="없음")] * 2)
    chat.choose("F-002")
    chat.say(WHEN)
    [answer] = chat.say("세금은 얼마예요?")
    assert answer.text == c.NOT_WRITTEN and answer.summary.product_id == "F-002" and answer.summary.to_ask == ["세금은 얼마예요?"]
    chat.choose("F-001")   # 마음이 바뀌어 다른 상품을 묻는 중에는 앞의 요약을 다시 내놓지 않는다
    chat.explain_llm.responses.insert(0, {"choice": "없음"})
    assert chat.say("가입은 어디서 해요?")[0].summary is None


def test_a_question_for_the_seller_says_which_product(make):
    chat = recommended(make, [turn("상품 질문", 1)], guide=[told(where="없음")])
    chat.say("1번 세금은 얼마예요?")
    assert chat.to_ask == [f"1번 세금은 얼마예요? ({MMF})"]


def test_what_the_cards_said_is_part_of_the_talk(make):
    chat = recommended(make, [turn("상품 질문")], guide=[told(where="답할 수 없음")])
    chat.say("아까 손해 얘기 다시요")
    assert "AI: 다음 두 상품을 추천합니다. 위험등급은 같습니다. 어느 상품이 더 궁금하신가요? 1번: 손해를 볼 수 있어요. 2번: 손해를 볼 수 있어요." in chat.explain_llm.calls[-1]["user"]


def test_a_protected_product_is_not_quizzed(make):
    chat = make([turn("원하는 것"), FULL], [["D-1"]], [NONE])
    chat.add_product(DEPOSIT)
    chat.say(WISH)
    last = chat.choose("D-1")[-1]
    assert last.text == c.SUMMED and last.summary.understood is None and last.options == []


def test_the_button_leaves_the_customers_words_in_the_talk(make):
    chat = recommended(make)
    said, asked = chat.choose("F-002")
    assert (said.role, said.text) == ("고객", "2번 상품 선택") and asked.options


def test_the_talk_goes_on_after_choosing_and_the_choice_can_change(make):
    chat = recommended(make, [turn("그 밖")])
    chat.choose("F-002")
    chat.say(WHEN)
    assert chat.say("고마워요")[-1].text == c.GUIDE
    chat.choose("F-001")
    chat.say(q.NOT_KEPT)
    assert [e.result for e in chat.log.entries if e.step == c.STEP_CHOICE] == [BOND, MMF]


def test_nothing_to_choose_yet(make):
    chat = make([turn("고름"), conditions()])   # 새로 바라는 것을 말한 것인지 먼저 본다
    assert chat.say("이거로 할게요")[-1].text == c.NOTHING_SHOWN
    with pytest.raises(ValueError):
        chat.choose("F-001")


def test_choosing_without_saying_which(make):
    chat = recommended(make, [turn("고름")])
    assert chat.say("그걸로 할게요")[-1].text == c.WHICH_PRODUCT and chat.quiz is None


# ---- 꺼내고 넣기, 되돌리기 ----

def again(chat, make):
    """저장했다가 다른 서버에서 이어 가는 것과 같게, JSON으로 바꿨다가 새 대화에 넣는다."""
    fresh = make()
    fresh.resume(TalkState.model_validate_json(chat.state().model_dump_json()))
    fresh.llm, fresh.recommend_llm, fresh.judge_llm, fresh.explain_llm = chat.llm, chat.recommend_llm, chat.judge_llm, chat.explain_llm
    return fresh


def test_a_talk_goes_on_from_what_was_saved_while_asking_back(make):
    chat = make([turn("원하는 것"), conditions(), turn("원하는 것"), conditions(months=36), turn("원하는 것"), conditions(months=36, won=30000000)], [["F-001"]], [NONE])
    chat.say("안전한 거 추천해 주세요")
    chat = again(chat, make)
    assert chat.suggestions() == c.REPLIES["period_months"] and chat.say("3년이요")[-1].text == c.QUESTIONS["amount_won"]
    chat = again(chat, make)
    assert chat.say("3천만 원이요")[-1].cards and chat.result.question == "안전한 거 추천해 주세요\n3년이요\n3천만 원이요"


def test_a_talk_goes_on_while_asking_whether_to_show(make):
    chat = make([turn("원하는 것"), FULL, turn("좋아요")], [["F-001"]], [{"needs": ["원금 보장"]}, need("안 맞음")])
    chat.say("원금 보장되는 걸로 노후 자금 3천만 원 3년이요")
    chat = again(chat, make)
    assert chat.suggestions() == c.SHOW_OR_NOT and chat.say("네 보여 주세요")[-1].cards[0].cautions == [NOT_PROTECTED, WHOLE_LOSS]


def test_a_talk_goes_on_in_the_middle_of_the_question_and_after_the_summary(make):
    chat = recommended(make, [turn("상품 질문")] * 2, guide=[told(where="없음")] * 2)
    chat.say("세금은요?")
    chat.choose("F-002")
    chat = again(chat, make)
    assert chat.say(q.UNSURE)[-1].options
    chat = again(chat, make)
    last = chat.say(WHEN)[-1]
    assert last.summary.to_ask == ["세금은요?"] and [e.step for e in chat.log.entries][-3:] == [c.STEP_QUIZ, c.STEP_CHOICE, "고객 승인"]
    chat = again(chat, make)
    assert chat.say("가입은 어디서 해요?")[-1].summary.to_ask == ["세금은요?", "가입은 어디서 해요?"]


def test_a_product_added_to_the_talk_comes_back_with_it(make):
    chat = make([turn("원하는 것"), FULL], [["D-1"]], [NONE])
    chat.add_product(DEPOSIT)
    chat = again(chat, make)
    assert [card.product_id for card in chat.say(WISH)[-1].cards] == ["D-1"] and chat.state().added == [DEPOSIT]


def test_a_talk_remembers_the_risk_type_it_was_held_for(make):
    """투자성향이 바뀌면 서버가 이 상담을 잇지 않는다. 예전 성향으로 권한 상품을 고를 수 없게."""
    assert make().state().risk_type == "안정형" and make(customer="C-D").state().risk_type is None


def test_what_was_saved_does_not_change_when_the_talk_goes_on(make):
    chat = recommended(make, [turn("그 밖")])
    kept = chat.state()
    before = kept.model_dump_json()
    chat.say("고마워요")
    assert kept.model_dump_json() == before and chat.state().title == WISH and make().state().title is None


def test_the_talk_itself_writes_no_files(make, tmp_path):
    """어디에 두는지는 보관함(app/talks.py)이 정한다. 버셀에는 파일을 쓸 수 없다."""
    chat = recommended(make)
    chat.choose("F-002")
    chat.say(WHEN)
    assert list(tmp_path.rglob("*")) == []


class Down:
    def chat_json(self, *_):
        raise ConnectionError("꺼짐")


STATE = ("wishes", "asked", "phase", "shown", "offered", "result", "log", "quiz", "to_ask", "messages")


def state(chat):
    return {name: list(value) if isinstance(value := getattr(chat, name), list) else value for name in STATE}


def test_failure_leaves_the_talk_as_it_was(make):
    """모델 서버가 꺼지면 대화는 그 말을 하기 전으로 돌아간다. 다시 보내면 이어진다."""
    chat = recommended(make, [turn("원하는 것"), FULL])
    before, chat.recommend_llm = state(chat), Down()
    with pytest.raises(ConnectionError):
        chat.say("1년만 할게요")
    assert state(chat) == before


def test_failure_while_choosing_leaves_the_talk_as_it_was(make):
    chat = recommended(make)
    before, works, chat.explain_llm = state(chat), chat.explain_llm, Down()
    with pytest.raises(ConnectionError):
        chat.choose("F-002")
    assert state(chat) == before
    chat.explain_llm = works
    assert chat.choose("F-002")[-1].options   # 켜지면 다시 누를 수 있다


def test_steps_are_told_as_they_happen(make):
    chat = make([turn("원하는 것"), FULL], [["F-001"]], [NONE])
    seen = []
    chat.say("노후 자금 3천만 원 3년이요", on_step=lambda e: seen.append(e.step))
    assert seen == ["위험 성향 확인", "조건 추출", "적합성 검사", "추천 선택", "꼭 원하는 것", c.STEP_CAUTION, c.STEP_COMPARE]


# ---- 눌러서 할 말 ----

def test_suggested_replies_follow_the_talk(make):
    chat = make([turn("원하는 것"), conditions(), turn("원하는 것"), FULL, turn("원하는 것"), FULL], [["F-001"], ["F-001"]], [NONE, {"needs": ["원금 보장"]}, need("안 맞음")])
    assert chat.suggestions() == c.FIRST_WORDS
    chat.say("추천해 주세요")
    assert chat.suggestions() == c.REPLIES["period_months"]
    chat.say("3년이요")
    assert chat.suggestions() == ["1번 상품 자세히 설명", "총보수와 환매수수료는 얼마인가요?", "더 안전한 상품으로 다시 추천"]
    chat.say("원금 보장되는 걸로 주세요")
    assert chat.suggestions() == c.SHOW_OR_NOT
    assert "두 상품의 위험등급 비교" in recommended(make).suggestions()


def test_nothing_is_suggested_without_a_diagnosis(make):
    assert make(customer="C-D").suggestions() == []


# ---- 상품이 많을 때: 검색해서 후보를 추린다 ----

WORDS = ["국채", "주식", "예금", "환매"]


@pytest.fixture
def searching(customer_by_id, products, tmp_path, monkeypatch):
    monkeypatch.setenv("DECISION_LOG_DIR", str(tmp_path))
    embedder = FakeEmbedder(WORDS)

    def build(talk=(), pick=(), judge=(), guide=(), customer="C-A", products=products):
        models = Ear(list(talk)), Picker(list(pick)), Judge(list(judge)), Guide(list(guide))
        return c.Chat(customer_by_id[customer], products, *models, retriever=Retriever(build_index(products, embedder), embedder))
    return build


def test_candidates_come_from_the_search(searching):
    steps = []
    chat = searching([turn("원하는 것"), FULL], [["F-001"]], [NONE])
    chat.say("노후 자금 3천만 원을 3년", steps.append)
    assert [s.step for s in steps].index("후보 검색") < [s.step for s in steps].index("추천 선택")
    assert [card.product_id for card in chat.shown] == ["F-001"]


def test_a_new_product_can_be_found_right_away(searching):
    chat = searching([turn("원하는 것"), FULL], [["D-1"]], [NONE])
    chat.add_product(DEPOSIT)
    chat.say("예금으로 노후 자금 3천만 원을 3년")
    assert [card.product_id for card in chat.shown] == ["D-1"]


def test_a_product_that_cannot_be_indexed_is_not_added(searching):
    chat = searching()
    chat.retriever.embedder.embed = lambda texts: (_ for _ in ()).throw(SearchError("꺼짐"))
    with pytest.raises(SearchError):
        chat.add_product(DEPOSIT)
    assert all(p.product_id != "D-1" for p in chat.products)


def test_refused_kind_is_told_even_when_only_a_few_excluded_products_are_kept(searching, products):
    """검색할 때 흐름은 제외 상품을 가까운 다섯 개만 돌려준다."""
    stocks = [products[0].model_copy(update={"product_id": f"S-{n}", "product_type": "주식형", "risk_grade": 1}) for n in range(9)]
    safe = next(p for p in products if p.product_id == "F-001")
    chat = searching([turn("원하는 것"), conditions("노후 자금", 36, 30000000, "주식형")], [["F-001"]], [NONE], products=[safe, *stocks])
    assert chat.say("주식형 펀드 넣어 주세요")[0].text.startswith("주식형 상품은")


def test_words_cut_by_a_line_break_are_shown_as_the_model_joined_them(searching):
    text = "이 투자신탁은 투자원금의 손\n실이 발생할 수 있습니다."
    fund = Product(product_id="F-001", category="증권", product_type="채권형", product_name=MMF, company="", risk_grade=6, description=text)
    chat = searching([turn("원하는 것"), FULL, turn("상품 질문", 1)], [["F-001"]], [NONE], [told((1, "손해를 볼 수 있어요.", "투자원금의 손실이 발생할 수 있습니다"))], products=[fund])
    chat.say("노후 자금 3천만 원을 3년")
    [answer] = chat.say("손해 볼 수 있어요?")
    assert [s.text for s in answer.sources] == ["이 투자신탁은 투자원금의 손실이 발생할 수 있습니다."]


def test_a_failed_search_keeps_the_products_shown_before(searching):
    talk = [turn("원하는 것"), FULL, turn("원하는 것"), FULL, turn("원하는 것"), FULL]
    chat = searching(talk, [["F-001"], ["F-001"]], [NONE, NONE])
    chat.say("노후 자금 3천만 원을 3년")
    works, chat.retriever.embedder.embed = chat.retriever.embedder.embed, lambda texts: (_ for _ in ()).throw(SearchError("꺼짐"))
    chat.say("더 안전하게 찾아 주세요")
    assert [card.product_id for card in chat.shown] == ["F-001"] and chat.wishes == ["노후 자금 3천만 원을 3년"]
    chat.choose("F-001")   # 앞서 권한 상품을 그대로 고를 수 있다
    chat.quiz, chat.retriever.embedder.embed = None, works
    chat.say("더 안전하게 찾아 주세요")
    assert chat.wishes == ["노후 자금 3천만 원을 3년", "더 안전하게 찾아 주세요"]
