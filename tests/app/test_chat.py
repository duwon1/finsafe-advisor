"""고객 대화(app/chat.py). 설계 6장의 가상 대화 열 개를 가짜 모델로 돌린다."""
import json

import pytest

from agents.caution import CAUTION_SYSTEM_PROMPT, NOT_PROTECTED
from agents.llm import FakeLLM
from agents.needs import INSURANCE_SYSTEM_PROMPT
from app import chat as c
from core.models import Product
from search.embedder import FakeEmbedder, SearchError
from search.index import Retriever, build_index

FEE = "총보수는 연 0.15%이며 환매수수료는 없다"
LOSS = "투자원금의 손실이 발생할 수 있다"
WHOLE_LOSS = f"예금자보호법에 따라 보호되지 않는 실적배당상품으로, {LOSS}."
BOND = "자산의 60% 이상을 잔존 만기 1년 이내의 국채와 통안채에 투자한다"
QUOTES = {"F-001": FEE, "F-002": BOND, "D-1": "예금자보호법에 따라 1억 원까지 보호된다", "P-1": "1 억 원까지 넣을 수 있다"}
DEPOSIT = Product(product_id="D-1", category="예금", product_type="정기예금", product_name="가상 든든 정기예금", company="가상은행",
                  principal_protected=True, description="만기까지 연 3.0% 이자를 준다. 예금자보호법에 따라 1억 원까지 보호된다.")


def turn(kind, number=None):
    return {"kind": kind, "product_number": number}


class Ear(FakeLLM):
    """보험을 찾느냐고 물으면 병원비를 말한 고객만 그렇다고 한다. 다른 물음에는 정한 답을 차례로 준다."""

    def chat_json(self, system, user, schema):
        if system == INSURANCE_SYSTEM_PROMPT:
            return schema(wants_insurance="병원비" in user)
        return super().chat_json(system, user, schema)


class Judge(FakeLLM):
    """주의 문장을 고르라고 하면 LOSS가 든 설명에서는 그 문장을 고른다. 다른 물음에는 정한 답을 차례로 준다."""

    picked = 0   # 주의 문장을 찾으려고 부른 횟수

    def chat_json(self, system, user, schema):
        if system == CAUTION_SYSTEM_PROMPT:
            self.picked += 1
            return schema(lose_money=LOSS if LOSS in user else "", leave_early="", not_protected="", can_change="")
        return super().chat_json(system, user, schema)


def conditions(purpose=None, months=None, won=None, kind=None):
    return {"purpose": purpose, "period_months": months, "amount_won": won, "product_type": kind, "risk_preference": None}


def picks(*ids):
    return {"recommendations": [{"product_id": i, "reasons": [{"text": f"{i} 이유예요.", "quote": QUOTES[i]}]} for i in ids]}


def checks(pid, *needs):
    ok = {"checks": [{"sentence": "s", "quote": QUOTES[pid], "difference": "없음", "verdict": "맞음"}]}
    return {**ok, "needs": [{"quote": QUOTES[pid], "answer": a} for a in needs]} if needs else ok


FULL = conditions("노후 자금", 36, 30000000)


@pytest.fixture
def make(customer_by_id, products, tmp_path, monkeypatch):
    monkeypatch.setenv("DECISION_LOG_DIR", str(tmp_path))

    def build(talk=(), pick=(), judge=(), customer="C-A", visitor="v1"):
        return c.Chat(customer_by_id[customer], products, Ear(list(talk)), FakeLLM(list(pick)), Judge(list(judge)), visitor=visitor)
    return build


def recommended(make, talk=(), pick=(), judge=()):
    """F-001과 F-002를 추천받은 상태의 대화."""
    chat = make([turn("원하는 것"), FULL, *talk], [picks("F-001", "F-002"), *pick],
                [{"needs": []}, checks("F-001"), checks("F-002"), *judge])
    chat.say("노후 자금 3천만 원을 3년 맡기고 싶어요")
    return chat


def test_asks_one_missing_thing_at_a_time_and_continues(make):
    chat = make([turn("원하는 것"), conditions(), turn("원하는 것"), conditions(months=36), turn("원하는 것"), conditions(months=36, won=30000000)],
                [picks("F-001")], [{"needs": []}, checks("F-001")])
    assert chat.say("안전한 거 추천해 주세요")[-1].text == c.QUESTIONS["period_months"]
    assert chat.say("3년이요")[-1].text == c.QUESTIONS["amount_won"]
    last = chat.say("3천만 원이요")[-1]   # 두 번 물었으므로 목적은 묻지 않는다
    assert [card.product_id for card in last.cards] == ["F-001"]
    assert last.cards[0].reasons[0].text == "F-001 이유예요."
    assert chat.result.question == "안전한 거 추천해 주세요\n3년이요\n3천만 원이요"


def test_changed_mind_is_added_after_the_earlier_words(make):
    chat = recommended(make, [turn("원하는 것"), conditions("노후 자금", 12, 30000000)], [picks("F-001")], [{"needs": []}, checks("F-001")])
    chat.say("아니다, 1년만 할게요")
    assert chat.result.question.splitlines() == ["노후 자금 3천만 원을 3년 맡기고 싶어요", "아니다, 1년만 할게요"]
    assert chat.result.conditions.period_months == 12 and [s.product_id for s in chat.shown] == ["F-001"]


def test_does_not_know_goes_straight_to_a_recommendation(make):
    chat = make([turn("원하는 것"), conditions(), turn("그냥 추천"), conditions()], [picks("F-001")], [{"needs": []}, checks("F-001")])
    chat.say("추천 좀요")
    assert chat.say("잘 모르겠어요")[-1].cards


def test_tells_first_when_no_product_meets_a_need(make):
    chat = make([turn("원하는 것"), FULL, turn("좋아요")], [picks("F-001")], [{"needs": ["원금 보장"]}, checks("F-001", "안 맞음")])
    told = chat.say("원금 보장되는 걸로 노후 자금 3천만 원 3년이요")[-1]
    assert told.text.startswith("제가 고른 상품 가운데 '원금 보장'에 맞는다고 확인된 것이 없어요.") and told.cards == [] and chat.shown == []   # 모든 상품을 본 것이 아니다
    shown = chat.say("네 보여 주세요")[-1]
    assert [(n.need, n.answer) for n in shown.cards[0].needs] == [("원금 보장", "안 맞음")]


def test_no_thanks_after_a_missing_need(make):
    chat = make([turn("원하는 것"), FULL, turn("싫어요"), conditions()], [picks("F-001")], [{"needs": ["원금 보장"]}, checks("F-001", "안 맞음")])
    chat.say("원금 보장되는 걸로 노후 자금 3천만 원 3년이요")
    assert chat.say("그럼 됐어요")[-1].text == c.NO_THANKS and chat.shown == []


def test_new_product_is_found_when_asked_again(make):
    chat = make([turn("원하는 것"), FULL, turn("원하는 것"), FULL], [picks("F-001"), picks("D-1")],
                [{"needs": ["원금 보장"]}, checks("F-001", "안 맞음"), {"needs": ["원금 보장"]}, checks("D-1", "맞음")])
    chat.say("원금 보장되는 걸로 노후 자금 3천만 원 3년이요")
    chat.add_product(DEPOSIT)
    last = chat.say("원금 보장되는 걸로 다시 찾아 주세요")[-1]
    assert [card.name for card in last.cards] == ["가상 든든 정기예금"]
    with pytest.raises(ValueError):
        chat.add_product(DEPOSIT)


def test_question_about_a_product(make):
    draft = {"found": True, "text": "환매수수료는 없어요.", "quote": FEE}
    chat = recommended(make, [turn("상품 질문", 1), draft], judge=[checks("F-001")])
    [answer] = chat.say("첫 번째 거 수수료 있어요?")
    assert (answer.text, answer.quote) == ("환매수수료는 없어요.", FEE + ".")


def test_question_without_saying_which_product(make):
    chat = recommended(make, [turn("상품 질문")])
    assert chat.say("수수료 있어요?")[-1].text == c.WHICH_PRODUCT


def test_unsuitable_kind_is_refused_with_the_reason(make):
    chat = make([turn("원하는 것"), conditions("목돈", 12, 30000000, "주식형")], [picks("F-001")], [{"needs": []}, checks("F-001")])
    last = chat.say("3천만 원으로 주식형 펀드 넣어 줘요")[-1]
    assert "주식형" in last.text and "안정형" in last.text and last.cards


def test_customer_without_a_diagnosis(make):
    chat = make(customer="C-D")
    assert "투자성향 진단" in chat.say("추천해 주세요")[-1].text and chat.shown == []


def test_talk_outside_the_consultation(make):
    assert make([turn("그 밖")]).say("오늘 날씨 어때요?")[-1].text == c.GUIDE


def test_choice_is_logged_and_the_talk_goes_on(make, tmp_path):
    chat = recommended(make, [turn("고름", 2), turn("그 밖")])
    last = chat.say("두 번째 걸로 할게요")[-1]
    assert last.text == c.CHOSEN and last.receipt.product_id == "F-002" and last.receipt.reasons[0].quote == BOND + "."
    assert [(e.step, e.result) for e in chat.log.entries][-2:] == [
        ("고객 선택", "가상 한빛 단기국공채 증권투자신탁[채권]"), ("고객 승인", "승인")]
    assert chat.say("고마워요")[-1].text == c.GUIDE   # 고른 뒤에도 대화가 이어진다
    chat.choose("F-001")                              # 마음이 바뀌면 다시 고른다
    [saved] = tmp_path.glob("*.json")
    assert [e["result"] for e in json.loads(saved.read_text(encoding="utf-8"))["entries"] if e["step"] == "고객 선택"][-1] == "가상 한빛 개인 MMF"


def test_recommendation_is_logged_even_if_nothing_is_chosen(make, tmp_path):
    recommended(make)
    assert len(list(tmp_path.glob("*.json"))) == 1


def test_talk_is_kept_for_its_own_customer(make):
    chat = recommended(make)
    make([turn("그 밖")], customer="C-B").say("안녕하세요")
    [talk] = c.load_talks("C-A", "v1")
    assert talk.chat_id == chat.chat_id and [m.text for m in talk.messages] == [m.text for m in chat.messages]
    assert c.load_talks("C-C", "v1") == [] and c.load_talks("C-A", "v2") == []


def test_a_talk_without_a_visitor_is_shown_to_nobody(make):
    """누구의 것인지 적히지 않은 옛 기록이다."""
    make([turn("그 밖")], visitor="").say("안녕하세요")
    assert c.load_talks("C-A", "") == [] and c.load_talks("C-A", "v1") == []


def test_latest_talk_comes_first(make):
    first, second = make([turn("그 밖")]), make([turn("그 밖")])
    first.created_at, second.created_at = "2026-12-01T09:00:00+09:00", "2026-12-02T09:00:00+09:00"
    second.say("안녕하세요")
    first.say("안녕하세요")
    assert [t.chat_id for t in c.load_talks("C-A", "v1")] == [second.chat_id, first.chat_id]


def test_failure_leaves_the_talk_as_it_was(make):
    """모델 서버가 꺼지면 대화는 그 말을 하기 전으로 돌아간다. 다시 보내면 이어진다."""
    chat = recommended(make, [turn("원하는 것"), FULL])
    before = {k: v for k, v in vars(chat).items() if k in ("wishes", "asked", "phase", "shown", "offered", "result", "log")}
    before, messages = {k: list(v) if isinstance(v, list) else v for k, v in before.items()}, list(chat.messages)

    class Down:
        def chat_json(self, *_):
            raise ConnectionError("꺼짐")
    chat.recommend_llm = Down()
    with pytest.raises(ConnectionError):
        chat.say("1년만 할게요")
    assert chat.messages == messages and {k: getattr(chat, k) for k in before} == before


def test_nothing_to_choose_yet(make):
    chat = make([turn("고름")])
    assert chat.say("이거로 할게요")[-1].text == c.NOTHING_SHOWN
    with pytest.raises(ValueError):
        chat.choose("F-001")


def test_unreadable_conditions_do_not_end_the_talk(make):
    chat = make([turn("원하는 것"), "not json", turn("원하는 것"), FULL], [picks("F-001")], [{"needs": []}, checks("F-001")])
    assert chat.say("음")[-1].text == c.TRY_AGAIN
    assert chat.say("노후 자금 3천만 원 3년이요")[-1].cards


def test_steps_are_told_as_they_happen(make):
    chat = make([turn("원하는 것"), FULL], [picks("F-001")], [{"needs": []}, checks("F-001")])
    seen = []
    chat.say("노후 자금 3천만 원 3년이요", on_step=lambda e: seen.append(e.step))
    assert seen[0] == "위험 성향 확인" and seen[-1] == c.STEP_CAUTION and "스스로 검사" in seen


def test_only_checked_sentences_reach_the_customer(make):
    lie = {"checks": [{"sentence": "s", "quote": LOSS, "difference": "손실이 날 수 있음", "verdict": "틀림"}]}
    chat = make([turn("원하는 것"), FULL], [picks("F-001")], [{"needs": []}, lie])
    card = chat.say("노후 자금 3천만 원 3년이요")[-1].cards[0]
    assert "F-001 이유예요." not in card.model_dump_json() and LOSS in card.reasons[0].quote and card.reasons[0].original


def test_suggested_replies_follow_the_talk(make):
    chat = make([turn("원하는 것"), conditions(), turn("원하는 것"), FULL, turn("원하는 것"), FULL], [picks("F-001"), picks("F-001")],
                [{"needs": []}, checks("F-001"), {"needs": ["원금 보장"]}, checks("F-001", "안 맞음")])
    assert chat.suggestions() == c.FIRST_WORDS
    chat.say("추천해 주세요")
    assert chat.suggestions() == c.REPLIES["period_months"]
    chat.say("3년이요")
    assert chat.suggestions()[0] == "1번은 손실이 날 수 있어요?"
    chat.say("원금 보장되는 걸로 주세요")
    assert chat.suggestions() == c.SHOW_OR_NOT


def test_nothing_is_suggested_without_a_diagnosis(make):
    assert make(customer="C-D").suggestions() == []


# ---- 실제 모델과 대화해 보고 찾은 것 (2026-12-23) ----

def test_refusal_that_names_a_new_wish_is_a_wish(make):
    """모델이 "아니요 그거 말고 채권형으로"를 거절로 읽어도, 새로 바라는 것이 있으면 다시 찾는다."""
    chat = recommended(make, [turn("싫어요"), conditions(kind="채권형"), conditions("노후 자금", 36, 30000000, "채권형")],
                       [picks("F-002")], [{"needs": []}, checks("F-002")])
    assert [card.product_id for card in chat.say("아니요 그거 말고 채권형으로 보여 주세요")[-1].cards] == ["F-002"]
    assert chat.result.conditions.product_type == "채권형"


def test_first_words_are_asked_back_even_if_read_as_just_recommend(make):
    chat = make([turn("그냥 추천"), conditions()])
    assert chat.say("괜찮은 펀드 하나 추천해 주세요")[-1].text == c.QUESTIONS["period_months"]


def test_protection_insurance_is_not_offered_for_money_to_grow(make):
    """건강보험은 돈을 맡겨 불리는 상품이 아니다. 보험을 찾는 고객에게만 후보에 넣는다. 찾는지는 고객의 말을 읽은 AI가 답한다."""
    chat = make([turn("원하는 것"), FULL, turn("원하는 것"), FULL], [picks("F-001"), picks("F-001")],
                [{"needs": []}, checks("F-001"), {"needs": []}, checks("F-001")])
    chat.add_product(Product(product_id="S-1", category="보험", product_type="저축보험", product_name="가상 저축보험", company="",
                             principal_protected=True, description="만기에 낸 보험료를 모두 돌려준다."))
    chat.say("노후 자금 3천만 원 3년이요")
    offered = chat.recommend_llm.calls[-1]["user"]
    assert "가상 새봄 든든 건강보험" not in offered and "가상 저축보험" in offered
    chat.say("병원비에 쓸 것도 같이 볼게요")   # "보험"이라는 글자가 없어도 된다
    assert "가상 새봄 든든 건강보험" in chat.recommend_llm.calls[-1]["user"]


def test_products_that_meet_the_need_come_first(make):
    chat = make([turn("원하는 것"), FULL], [picks("F-001", "D-1")],
                [{"needs": ["원금 보장"]}, checks("F-001", "안 맞음"), checks("D-1", "맞음")])
    chat.add_product(DEPOSIT)
    assert [card.product_id for card in chat.say("원금 보장되는 걸로 노후 자금 3천만 원 3년이요")[-1].cards] == ["D-1", "F-001"]


# ---- 코드 검토에서 찾은 것 (2026-12-23) ----

def test_rejected_answer_never_reaches_the_customer(make):
    draft = {"found": True, "text": "원금은 걱정 없어요.", "quote": FEE}
    lie = {"checks": [{"sentence": "s", "quote": LOSS, "difference": "손실이 날 수 있음", "verdict": "틀림"}]}
    chat, seen = recommended(make, [turn("상품 질문", 1), draft], judge=[lie]), []
    [answer] = chat.say("1번은 원금 걱정 없어요?", on_step=lambda e: seen.append(e.step))
    assert "걱정 없어요" not in answer.text and LOSS in answer.text and answer.quote is None and seen == [c.STEP_ANSWER]


def test_a_broken_talk_file_does_not_hide_the_others(make, tmp_path):
    make([turn("그 밖")]).say("안녕하세요")
    (tmp_path / "chats" / "broken.json").write_text("", encoding="utf-8")
    assert len(c.load_talks("C-A", "v1")) == 1


def test_talk_that_could_not_be_saved_is_taken_back(make, monkeypatch):
    chat = make([turn("그 밖")])
    monkeypatch.setattr(c.Chat, "save", lambda self: (_ for _ in ()).throw(OSError("꽉 참")))
    with pytest.raises(OSError):
        chat.say("안녕하세요")
    assert len(chat.messages) == 1


def test_source_sentences_are_shown_untouched(make):
    chat = make([turn("원하는 것"), FULL], [picks("P-1")], [{"needs": []}, {"checks": [{"sentence": "s", "quote": "1 억 원까지 넣을 수 있다", "difference": "다름", "verdict": "틀림"}]}])
    chat.add_product(Product(product_id="P-1", category="예금", product_type="예금", product_name="가상", company="", principal_protected=True, description="1 억 원까지 넣을 수 있다."))
    assert chat.say("노후 자금 3천만 원 3년이요")[-1].cards[0].reasons[0].text == "1 억 원까지 넣을 수 있다."   # 원문은 한 글자도 바꾸지 않는다


def test_cautions_are_always_on_the_card_and_the_receipt(make):
    chat = recommended(make)
    assert chat.shown[0].cautions == [NOT_PROTECTED, WHOLE_LOSS] and all(card.cautions[0] == NOT_PROTECTED for card in chat.shown)
    assert chat.choose("F-001")[-1].receipt.cautions == chat.shown[0].cautions


def test_caution_is_not_repeated_as_a_reason(make):
    """틀린 이유가 원문으로 바뀌면 주의 문장이 이유 자리에 온다. 주의에 이미 있으므로 이유에서는 뺀다."""
    lie = {"checks": [{"sentence": "s", "quote": LOSS, "difference": "손실이 날 수 있음", "verdict": "틀림"},
                      {"sentence": "s", "quote": FEE, "difference": "없음", "verdict": "맞음"}]}
    two = {"recommendations": [{"product_id": "F-001", "reasons": [{"text": "원금 걱정이 없어요.", "quote": FEE}, {"text": "환매수수료가 없어요.", "quote": FEE}]}]}
    card = make([turn("원하는 것"), FULL], [two], [{"needs": []}, lie]).say("노후 자금 3천만 원 3년이요")[-1].cards[0]
    assert [(r.text, r.original) for r in card.reasons] == [("환매수수료가 없어요.", False)] and "투자원금의 손실" in card.cautions[-1]


# ---- 상품이 많을 때: 검색해서 후보를 추린다 ----

WORDS = ["국채", "주식", "예금", "환매"]


@pytest.fixture
def searching(customer_by_id, products, tmp_path, monkeypatch):
    monkeypatch.setenv("DECISION_LOG_DIR", str(tmp_path))
    embedder = FakeEmbedder(WORDS)

    def build(talk=(), pick=(), judge=(), customer="C-A", products=products):
        models = Ear(list(talk)), FakeLLM(list(pick)), Judge(list(judge))
        return c.Chat(customer_by_id[customer], products, *models, retriever=Retriever(build_index(products, embedder), embedder))
    return build


def test_candidates_come_from_the_search(searching):
    steps = []
    chat = searching([turn("원하는 것"), FULL], [picks("F-001")], [{"needs": []}, checks("F-001")])
    chat.say("노후 자금 3천만 원을 3년", steps.append)
    assert [s.step for s in steps].index("후보 검색") < [s.step for s in steps].index("추천 선택")
    assert [card.product_id for card in chat.shown] == ["F-001"]


def test_a_new_product_can_be_found_right_away(searching):
    chat = searching([turn("원하는 것"), FULL], [picks("D-1")], [{"needs": []}, checks("D-1")])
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
    chat = searching([turn("원하는 것"), conditions("노후 자금", 36, 30000000, "주식형")], [picks("F-001")], [{"needs": []}, checks("F-001")],
                     products=[safe, *stocks])
    assert chat.say("주식형 펀드 넣어 주세요")[0].text.startswith("말씀하신 주식형 상품은")


def test_words_cut_by_a_line_break_are_shown_as_the_model_joined_them(searching):
    text = "환매수수료는 없으나 이 투자신탁은 투자원금의 손\n실이 발생할 수 있습니다."
    fund = Product(product_id="F-001", category="증권", product_type="채권형", product_name="가상 줄바꿈 펀드", company="", risk_grade=6, description=text)
    pick = {"recommendations": [{"product_id": "F-001", "reasons": [{"text": "환매수수료가 없어요.", "quote": "환매수수료는 없으나"}]}]}
    caught = {"checks": [{"sentence": "s", "quote": "투자원금의 손실이 발생할 수 있습니다", "difference": "위험을 뺌", "verdict": "틀림"}]}
    chat = searching([turn("원하는 것"), FULL], [pick], [{"needs": []}, caught], products=[fund])
    [reason] = chat.say("노후 자금 3천만 원을 3년")[0].cards[0].reasons
    assert (reason.text, reason.original) == ("환매수수료는 없으나 이 투자신탁은 투자원금의 손실이 발생할 수 있습니다.", True)


def test_a_failed_search_keeps_the_products_shown_before(searching):
    talk = [turn("원하는 것"), FULL, turn("원하는 것"), FULL, turn("원하는 것"), FULL]
    chat = searching(talk, [picks("F-001"), picks("F-001")], [{"needs": []}, checks("F-001")] * 2)
    chat.say("노후 자금 3천만 원을 3년")
    works, chat.retriever.embedder.embed = chat.retriever.embedder.embed, lambda texts: (_ for _ in ()).throw(SearchError("꺼짐"))
    chat.say("더 안전하게 찾아 주세요")
    assert [card.product_id for card in chat.shown] == ["F-001"] and chat.wishes == ["노후 자금 3천만 원을 3년"]
    chat.choose("F-001")   # 앞서 권한 상품을 그대로 고를 수 있다
    chat.retriever.embedder.embed = works
    chat.say("더 안전하게 찾아 주세요")
    assert chat.wishes == ["노후 자금 3천만 원을 3년", "더 안전하게 찾아 주세요"]


# ---- 코드 검토에서 찾은 것 (2026-12-24) ----

def test_cautions_are_looked_for_only_when_the_cards_are_shown_and_once_per_product(make):
    chat = make([turn("원하는 것"), FULL, turn("좋아요"), turn("원하는 것"), FULL], [picks("F-001"), picks("F-001")],
                [{"needs": ["원금 보장"]}, checks("F-001", "안 맞음"), {"needs": []}, checks("F-001")])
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


def test_a_reason_that_is_part_of_a_caution_is_not_repeated(make):
    lie = {"checks": [{"sentence": "s", "quote": "손실이 발생할 수 있다", "difference": "손실이 날 수 있음", "verdict": "틀림"}, {"sentence": "s", "quote": FEE, "difference": "없음", "verdict": "맞음"}]}
    two = {"recommendations": [{"product_id": "F-001", "reasons": [{"text": "원금 걱정이 없어요.", "quote": FEE}, {"text": "환매수수료가 없어요.", "quote": FEE}]}]}
    card = make([turn("원하는 것"), FULL], [two], [{"needs": []}, lie]).say("노후 자금 3천만 원 3년이요")[-1].cards[0]
    assert [r.text for r in card.reasons] == ["환매수수료가 없어요."]
