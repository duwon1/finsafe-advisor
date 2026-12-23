"""고객 대화(app/chat.py). 설계 6장의 가상 대화 열 개를 가짜 모델로 돌린다."""
import pytest

from agents.llm import FakeLLM
from app import chat as c
from core.models import Product

FEE = "총보수는 연 0.15%이며 환매수수료는 없다"
LOSS = "투자원금의 손실이 발생할 수 있다"
BOND = "자산의 60% 이상을 잔존 만기 1년 이내의 국채와 통안채에 투자한다"
QUOTES = {"F-001": FEE, "F-002": BOND, "D-1": "예금자보호법에 따라 1억 원까지 보호된다"}
DEPOSIT = Product(product_id="D-1", category="예금", product_type="정기예금", product_name="가상 든든 정기예금", company="가상은행",
                  principal_protected=True, description="만기까지 연 3.0% 이자를 준다. 예금자보호법에 따라 1억 원까지 보호된다.")


def turn(kind, number=None):
    return {"kind": kind, "product_number": number}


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

    def build(talk=(), pick=(), judge=(), customer="C-A"):
        return c.Chat(customer_by_id[customer], products, FakeLLM(list(talk)), FakeLLM(list(pick)), FakeLLM(list(judge)))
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
    assert "'원금 보장'에 맞는 상품은" in told.text and told.cards == [] and chat.shown == []
    shown = chat.say("네 보여 주세요")[-1]
    assert [(n.need, n.answer) for n in shown.cards[0].needs] == [("원금 보장", "안 맞음")]


def test_no_thanks_after_a_missing_need(make):
    chat = make([turn("원하는 것"), FULL, turn("싫어요")], [picks("F-001")], [{"needs": ["원금 보장"]}, checks("F-001", "안 맞음")])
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
    assert (answer.text, answer.quote) == ("환매수수료는 없어요.", FEE)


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


def test_choice_waits_for_staff_and_is_logged(make, tmp_path):
    chat = recommended(make, [turn("고름", 2)])
    assert "직원 확인" in chat.say("두 번째 걸로 할게요")[-1].text and chat.phase == "직원 확인"
    assert chat.say("언제 돼요?")[-1].text == c.WAITING   # 기다리는 동안에는 모델을 부르지 않는다
    assert chat.staff(True)[-1].text == c.DONE and chat.phase == "끝"
    assert chat.say("고마워요")[-1].text == c.DONE
    steps = [(e.step, e.result) for e in chat.log.entries][-3:]
    assert steps == [("고객 선택", "가상 한빛 단기국공채 증권투자신탁[채권]"), ("고객 승인", "승인"), ("직원 확인", "확인")]
    assert len(list(tmp_path.glob("*.json"))) == 1


def test_staff_sends_it_back(make):
    chat = recommended(make)
    chat.choose("F-001")
    assert "비상금은 남겨 두세요" in chat.staff(False, "비상금은 남겨 두세요")[-1].text
    assert chat.phase == "대화" and chat.log.entries[-1].result == "돌려보냄"


def test_nothing_to_choose_yet(make):
    chat = make([turn("고름")])
    assert chat.say("이거로 할게요")[-1].text == c.NOTHING_SHOWN
    with pytest.raises(ValueError):
        chat.choose("F-001")
    with pytest.raises(ValueError):
        chat.staff(True)


def test_unreadable_conditions_do_not_end_the_talk(make):
    chat = make([turn("원하는 것"), "not json", turn("원하는 것"), FULL], [picks("F-001")], [{"needs": []}, checks("F-001")])
    assert chat.say("음")[-1].text == c.TRY_AGAIN
    assert chat.say("노후 자금 3천만 원 3년이요")[-1].cards


def test_steps_are_told_as_they_happen(make):
    chat = make([turn("원하는 것"), FULL], [picks("F-001")], [{"needs": []}, checks("F-001")])
    seen = []
    chat.say("노후 자금 3천만 원 3년이요", on_step=lambda e: seen.append(e.step))
    assert seen[0] == "위험 성향 확인" and seen[-1] == "사실 검증" and "스스로 검사" in seen


def test_only_checked_sentences_reach_the_customer(make):
    lie = {"checks": [{"sentence": "s", "quote": LOSS, "difference": "손실이 날 수 있음", "verdict": "틀림"}]}
    chat = make([turn("원하는 것"), FULL], [picks("F-001")], [{"needs": []}, lie])
    card = chat.say("노후 자금 3천만 원 3년이요")[-1].cards[0]
    assert "F-001 이유예요." not in card.model_dump_json() and LOSS in card.reasons[0].text
