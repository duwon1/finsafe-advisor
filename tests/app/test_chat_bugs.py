"""고치기 전에 떨어져야 하는 시험."""
from app import chat as c
from app.quiz import UNSURE
from test_chat import FULL, NONE, WISH, make, recommended, told, turn  # noqa: F401
from test_web import ACCOUNT, open_client, say  # noqa: F401


def test_the_button_for_not_knowing_is_never_refused(make):
    """되물은 말의 버튼 "잘 모르겠습니다"를 모델이 '그 밖'으로 읽어, 금융상품에 대한 질문에만 답할 수 있다고 했다."""
    unknown = {**FULL, "period_months": None}
    chat = make([turn("원하는 것"), unknown], [["F-001", "F-002"]], [NONE])
    assert chat.say(WISH)[-1].text == c.QUESTIONS["period_months"] and UNSURE in chat.suggestions()
    hear = chat.llm.chat_json
    chat.llm.chat_json = lambda system, user, schema: schema(kind="그 밖") if schema.__name__ == "Turn" else schema(**unknown) if "period_months" in schema.model_fields else hear(system, user, schema)
    assert len(chat.say(UNSURE)[-1].cards) == 2


def test_the_buttons_stay_after_general_knowledge(make):
    """기간을 되물은 뒤 고객이 낱말을 물으면, 기간의 버튼이 사라지고 처음의 버튼이 나왔다."""
    chat = make([turn("원하는 것"), {**FULL, "period_months": None}, turn("상품 질문")])
    chat.explain_llm.knows = "ETF는 거래소에서 사고파는 펀드입니다."
    chat.say(WISH)
    chat.say("ETF가 뭐예요?")
    assert chat.suggestions() == c.REPLIES["period_months"]


def test_an_open_talk_elsewhere_does_not_take_these_words(open_client):
    """다른 창에서 새 상담을 열면, 앞 창의 말이 보이지 않는 새 상담으로 들어갔다."""
    client = open_client(who="A")
    old = client.get("/api/chat").json().get("chat_id", "old")
    client.post("/api/chat/new", json={})
    response = client.post("/api/chat/say", json={"text": "1번 상품 자세히 설명", "chat_id": old})
    assert response.status_code == 409 and "새 상담" in response.json()["detail"]
    assert len(client.get("/api/chat").json()["messages"]) == 1


def test_a_talk_that_cannot_be_opened_says_so_in_korean(open_client):
    answer = open_client(who="A").get("/api/talks/none")
    assert answer.status_code == 404 and answer.json()["detail"] == "이 상담 내역은 불러올 수 없습니다."


def test_the_offer_is_dropped_when_something_else_is_asked(make):
    """맞지 않는 상품이라도 볼지 물은 뒤 고객이 조건을 바꾸면, 금액을 물으면서 "네, 보여 주세요" 버튼을 보였다."""
    unknown = {**FULL, "period_months": None, "amount_won": None}
    chat = make([turn("원하는 것"), unknown, turn("그냥 추천"), unknown, turn("원하는 것"), unknown], [["F-001"]], [{"needs": ["원금 보장"]}, {"needs": [{"quote": "투자원금의 손실이 발생할 수 있다", "answer": "안 맞음"}]}])
    chat.say("원금 보장되는 노후 자금이요")
    chat.say("그냥 추천해 주세요")
    assert chat.suggestions() == c.SHOW_OR_NOT
    assert chat.say("채권형으로 바꿔 주세요")[-1].text == c.QUESTIONS["amount_won"]
    assert chat.suggestions() == c.REPLIES["amount_won"] and not chat.offered
