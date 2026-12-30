"""서버(app/web.py). 가짜 모델로 로그인부터 선택 기록까지 돌린다."""
import json
import re
import threading

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from agents.llm import FakeLLM  # noqa: E402
from app import desk, door, members, pages, talking, web  # noqa: E402
from app.accounts import demo_accounts  # noqa: E402
from app.catalog import FICTIONAL_NOTE, REAL_NOTE, Catalog, open_catalog  # noqa: E402
from app.talks import FileTalks  # noqa: E402
from core.models import Product  # noqa: E402
from search.embedder import FakeEmbedder, SearchError  # noqa: E402

ACCOUNT = {a["login_id"][-1].upper(): {"login_id": a["login_id"], "password": a["password"]} for a in demo_accounts()}
LIE = "수수료가 없어서 원금 걱정이 없어요."
LOSS = "투자원금의 손실이 발생할 수 있다"
WISH = {"kind": "원하는 것", "product_number": None}
FULL = {"purpose": "노후 자금", "period_months": 36, "amount_won": 30000000, "product_type": None, "risk_preference": None}
CAUTIONS = {"lose_money": LOSS, "leave_early": "", "not_protected": "", "can_change": ""}
COMPARED = {"products": [{"product_number": 1, "invests": {"text": LIE, "quote": "원금을 보장하는 상품이다"}, "loses": {"text": "손해를 볼 수 있어요.", "quote": LOSS}}]}
DEPOSIT = {"name": "가상 든든 정기예금", "category": "예금", "kind": "정기예금", "grade": None, "protected": True, "description": "연 3.0% 이자를 준다."}


class Down:
    def chat_json(self, *_):
        raise ConnectionError("꺼짐")


@pytest.fixture
def open_client(tmp_path, monkeypatch):
    monkeypatch.setenv("DECISION_LOG_DIR", str(tmp_path))

    def build(models=None, who=None, confirm=True):
        client = TestClient(web.create_app(models or (lambda: (FakeLLM([WISH, FULL, {"wants_insurance": False}]), FakeLLM([{"picks": [1]}]), FakeLLM([{"needs": []}, CAUTIONS]), FakeLLM([COMPARED, {"when": ""}]))), door=door.PasswordDoor()))
        if who:
            assert client.post("/api/login", json=ACCOUNT[who]).status_code == 200
            if confirm:
                assert client.post("/api/profile", json={"unchanged": True}).json()["ok"]
        return client
    return build


def say(client, text="노후 자금 3천만 원을 3년 맡기고 싶어요"):
    response = client.post("/api/chat/say", json={"text": text})
    assert response.status_code == 200
    return [json.loads(line) for line in response.text.splitlines()]


def past(client):
    """지난 상담의 목록. 상담 화면을 열 때 대화와 함께 온다."""
    return client.get("/api/chat").json()["talks"]


def test_pages_lead_to_the_next_step(open_client):
    client = open_client()

    def goes(page):
        return client.get(page, follow_redirects=False).headers.get("location")
    assert client.get("/").status_code == 200 and client.get("/login").status_code == 200
    assert goes("/profile") == "/login" and goes("/chat") == "/login"
    client.post("/api/login", json=ACCOUNT["A"])
    assert goes("/login") == "/chat" and goes("/chat") == "/profile" and client.get("/profile").status_code == 200
    client.post("/api/profile", json={"unchanged": True})
    page = client.get("/chat", follow_redirects=False)
    assert page.status_code == 200 and page.headers["cache-control"] == "no-store"   # 로그아웃한 뒤 뒤로 가기로 대화가 보이지 않게
    assert goes("/login") == "/chat"   # 이미 확인했으면 다시 묻지 않고 하던 대화로 간다


def test_sign_in_and_out(open_client):
    client = open_client()
    assert client.post("/api/login", json={"login_id": ACCOUNT["A"]["login_id"], "password": "x"}).status_code == 401
    assert client.get("/api/me").status_code == 401
    cookie = client.post("/api/login", json=ACCOUNT["A"]).headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=lax" in cookie
    me = client.get("/api/me").json()
    assert (me["label"], me["risk_type"], me["state"], me["grades"]) == ("김순영", "안정형", "있음", "6등급")
    for leave in (lambda: client.post("/api/login", json=ACCOUNT["B"]), lambda: client.post("/api/logout")):
        old = client.cookies[door.COOKIE]
        leave()
        client.cookies.clear()
        client.cookies.set(door.COOKIE, old)   # 다시 로그인하거나 로그아웃한 뒤에는 옛 쿠키로 들어가지 못한다
        assert client.get("/api/me").status_code == 401
        client.cookies.clear()
        client.post("/api/login", json=ACCOUNT["A"])


def test_talk_needs_a_confirmed_diagnosis(open_client):
    client = open_client(who="A", confirm=False)
    assert client.get("/api/chat").status_code == 403 and client.post("/api/chat/say", json={"text": "안녕"}).status_code == 403
    assert client.post("/api/profile", json={"unchanged": False}).json() == {"ok": False, "text": members.CHANGED}
    assert client.get("/api/chat").status_code == 403
    client.post("/api/profile", json={"unchanged": True})
    assert client.get("/api/chat").status_code == 200
    client.post("/api/profile", json={"unchanged": False})   # 대화를 하다가도 바뀌었다고 하면 닫힌다
    assert client.get("/api/chat").status_code == 403


def test_customer_without_a_diagnosis_cannot_open_a_talk(open_client):
    client = open_client(who="D", confirm=False)
    assert client.post("/api/profile", json={"unchanged": True}).json() == {"ok": False, "text": members.NO_DIAGNOSIS["없음"]}
    assert client.get("/api/chat").status_code == 403


def test_choosing_a_risk_type_opens_a_talk(open_client):
    client = open_client(who="D", confirm=False)
    assert client.post("/api/risk", json={"risk_type": "안정형"}).json() == {"ok": True}
    me = client.get("/api/me").json()
    assert (me["risk_type"], me["state"], me["member"]) == ("안정형", "있음", False) and client.get("/api/chat").status_code == 200


def test_google_and_leaving_are_closed_with_the_old_login(open_client):
    client = open_client(who="A")
    assert [client.get(p, follow_redirects=False).status_code for p in ("/auth/google", "/auth/callback")] == [404, 404]
    assert client.post("/api/leave").status_code == 404   # 여럿이 함께 쓰는 계정은 지울 수 없다


def test_expired_diagnosis_cannot_open_a_talk(open_client, monkeypatch):
    client = open_client(who="A", confirm=False)
    for part in (desk, members):
        monkeypatch.setattr(part, "diagnosis_state", lambda *_: "기한 지남")
    assert client.post("/api/profile", json={"unchanged": True}).json() == {"ok": False, "text": members.NO_DIAGNOSIS["기한 지남"]}
    assert client.get("/api/me").json()["guide"] and client.get("/api/chat").status_code == 403


def test_steps_come_first_and_a_sentence_without_ground_never_goes_out(open_client):
    client = open_client(who="A")
    lines = say(client)
    assert [line["type"] for line in lines] == ["step"] * (len(lines) - 1) + ["done"] and len(lines) > 5
    [message] = lines[-1]["messages"]
    [line] = message["cards"][0]["lines"]
    assert line["text"] == "손해를 볼 수 있어요." and LOSS in line["source"]["text"]
    assert LIE not in json.dumps(message, ensure_ascii=False)
    assert "근거를 찾지 못한 문장 1개는 제외했습니다." in [step["note"] for step in message["steps"]]   # 뺐다는 것은 숨기지 않는다
    again = client.get("/api/chat").json()   # 새로 고쳐도 그대로다
    assert again["messages"][-1] == message and again["suggestions"] == lines[-1]["suggestions"] and again["choosable"] == ["F-001"]


def test_choice_is_recorded_and_seen_in_past_talks_of_its_owner_only(open_client):
    client = open_client(who="A")
    say(client)
    said, asked = client.post("/api/chat/choose", json={"product_id": "F-001"}).json()["messages"]
    assert (said["role"], said["text"]) == ("고객", "1번 상품 선택") and len(asked["options"]) == 3
    summary = say(client, "아니요, 원금을 잃을 수 있습니다")[-1]["messages"][-1]["summary"]
    assert (summary["product_id"], summary["understood"]) == ("F-001", "확인함")
    assert client.post("/api/chat/choose", json={"product_id": "F-999"}).status_code == 409
    assert past(client) == []   # 지금 하는 대화는 지난 상담이 아니다
    client.post("/api/chat/new")
    [talk] = past(client)
    assert talk["title"] == "노후 자금 3천만 원을 3년 맡기고 싶어요"
    assert client.get(f"/api/talks/{talk['chat_id']}").json()["messages"][-1]["summary"]["product_id"] == "F-001"
    other = open_client(who="B")
    assert past(other) == [] and other.get(f"/api/talks/{talk['chat_id']}").status_code == 404
    assert other.get("/api/talks/..%2F..%2Fx").status_code == 404


def test_another_browser_with_the_same_account_does_not_see_the_talk(open_client):
    """계정 네 개를 모두가 함께 쓴다. 계정만 같다고 앞사람의 상담을 보여 주면 안 된다."""
    mine = open_client(who="A")
    say(mine)
    mine.post("/api/chat/new")
    [talk] = past(mine)
    other = TestClient(mine.app)
    other.post("/api/login", json=ACCOUNT["A"])
    other.post("/api/profile", json={"unchanged": True})
    assert past(other) == [] and other.get(f"/api/talks/{talk['chat_id']}").status_code == 404
    mine.post("/api/logout")   # 같은 브라우저로 다시 들어오면 자기 상담은 그대로 보인다
    mine.post("/api/login", json=ACCOUNT["A"])
    mine.post("/api/profile", json={"unchanged": True})
    assert [t["chat_id"] for t in past(mine)] == [talk["chat_id"]]


def two_talks():
    """상담을 두 번 하고, 그 가운데 하나에서 상품을 고를 수 있는 모델."""
    return FakeLLM([WISH, FULL, {"wants_insurance": False}] * 2), FakeLLM([{"picks": [1]}] * 2), FakeLLM([{"needs": []}, CAUTIONS] * 2), FakeLLM([COMPARED, COMPARED, {"when": ""}])


def test_a_past_talk_goes_on_where_it_stopped(open_client):
    client = open_client(models=two_talks, who="A")
    say(client)
    first, before = client.cookies[desk.CHAT], client.get("/api/chat").json()
    client.post("/api/chat/new")
    say(client)
    second = client.cookies[desk.CHAT]
    assert client.post(f"/api/talks/{first}/open").json() == {"ok": True}
    now = client.get("/api/chat").json()
    assert now["chat_id"] == first and {**now, "talks": []} == before
    assert [t["chat_id"] for t in now["talks"]] == [second]   # 하던 상담은 지난 상담으로 남는다
    assert client.post("/api/chat/choose", json={"product_id": "F-001"}).status_code == 200   # 그때 권한 상품을 고르고 이해 확인과 요약까지 간다
    assert say(client, "아니요, 원금을 잃을 수 있습니다")[-1]["messages"][-1]["summary"]["product_id"] == "F-001"
    assert len(client.get("/api/chat").json()["messages"]) == 7 and len(client.get(f"/api/talks/{second}").json()["messages"]) == 3


@pytest.mark.parametrize("what", ["open", "delete"])
def test_a_talk_of_someone_else_is_neither_opened_nor_deleted(open_client, what):
    mine = open_client(who="A")
    say(mine)
    chat_id = mine.cookies[desk.CHAT]
    other = open_client(who="B")
    before = other.cookies[desk.CHAT]
    for number in (chat_id, "00000000-0000-4000-8000-000000000000", "..%2Fx"):
        assert other.post(f"/api/talks/{number}/{what}").status_code == 404
    assert other.cookies[desk.CHAT] == before and len(mine.get("/api/chat").json()["messages"]) == 3
    assert TestClient(mine.app).post(f"/api/talks/{chat_id}/{what}").status_code == 401


def slow_talk(entered, leave):
    class Slow(FakeLLM):
        def chat_json(self, *args):
            entered.set()
            leave.wait(10)
            return super().chat_json(*args)
    return Slow([WISH, FULL, {"wants_insurance": False}]), FakeLLM([{"picks": [1]}]), FakeLLM([{"needs": []}, CAUTIONS]), FakeLLM([COMPARED, {"when": ""}])


def test_an_answer_stays_in_its_own_talk_while_another_is_opened(open_client):
    entered, leave = threading.Event(), threading.Event()
    client = open_client(models=lambda: slow_talk(entered, leave), who="A")
    first, tab = client.cookies[desk.CHAT], TestClient(client.app, cookies=client.cookies)
    answer = threading.Thread(target=say, args=(client,))
    answer.start()
    assert entered.wait(10)
    try:
        tab.post("/api/chat/new")
        second = tab.cookies[desk.CHAT]
        assert tab.get("/api/chat").json()["busy"] is False
        assert tab.post(f"/api/talks/{first}/open").json() == {"ok": True} and tab.get("/api/chat").json()["busy"] is True   # 만들고 있는 상담으로 돌아와도 기다릴 수 있다
        tab.post("/api/chat/new")
    finally:
        leave.set()
        answer.join()
    assert second != first and len(tab.get("/api/chat").json()["messages"]) == 1
    tab.post(f"/api/talks/{first}/open")
    assert len(tab.get("/api/chat").json()["messages"]) == 3


def test_words_meant_for_another_talk_are_not_mixed_in(open_client):
    """두 창을 열어 두고 한 창에서 상담을 바꿨다. 다른 창에 보이는 상담은 이제 지금 상담이 아니다."""
    client = open_client(who="A")
    say(client)
    seen = client.cookies[desk.CHAT]
    client.post("/api/chat/new")
    for path, body in (("say", {"text": "2번은 어떤가요?"}), ("choose", {"product_id": "F-001"})):
        refused = client.post(f"/api/chat/{path}", json={**body, "chat_id": seen})
        assert (refused.status_code, refused.json()["detail"]) == (409, talking.MOVED)
    assert len(client.get("/api/chat").json()["messages"]) == 1


def test_a_deleted_past_talk_is_gone(open_client):
    client = open_client(who="A")
    say(client)
    first = client.cookies[desk.CHAT]
    client.post("/api/chat/new")
    now = client.cookies[desk.CHAT]
    assert client.post(f"/api/talks/{first}/delete").json() == {"ok": True}
    assert past(client) == [] and client.cookies[desk.CHAT] == now
    assert client.get(f"/api/talks/{first}").status_code == client.post(f"/api/talks/{first}/open").status_code == 404


def test_deleting_the_talk_being_answered_opens_an_empty_one(open_client):
    entered, leave = threading.Event(), threading.Event()
    client = open_client(models=lambda: slow_talk(entered, leave), who="A")
    first, tab = client.cookies[desk.CHAT], TestClient(client.app, cookies=client.cookies)
    answer = threading.Thread(target=say, args=(client,))
    answer.start()
    assert entered.wait(10)
    try:
        assert tab.post(f"/api/talks/{first}/delete").json() == {"ok": True}
    finally:
        leave.set()
        answer.join()
    assert tab.cookies[desk.CHAT] != first and past(tab) == [] and len(tab.get("/api/chat").json()["messages"]) == 1   # 늦게 끝난 답이 되살리지 않는다
    assert tab.get(f"/api/talks/{first}").status_code == 404


def test_the_browser_mark_cannot_be_read_by_a_script(open_client):
    client = open_client()
    client.post("/api/login", json=ACCOUNT["A"])
    first = client.cookies[door.VISITOR]
    cookie = next(c for c in client.post("/api/login", json=ACCOUNT["B"]).headers.get_list("set-cookie") if c.startswith(door.VISITOR)).lower()
    assert len(first) >= 32 and client.cookies[door.VISITOR] == first   # 계정을 바꿔도 브라우저의 표는 그대로다
    assert "httponly" in cookie and "samesite=lax" in cookie and "max-age=2592000" in cookie


def test_server_down_keeps_the_talk_and_allows_another_try(open_client):
    client = open_client(models=lambda: (Down(),) * 4, who="A")
    for _ in range(2):
        assert say(client) == [{"type": "error", "text": talking.SERVER_DOWN}]
    assert len(client.get("/api/chat").json()["messages"]) == 1


def test_server_down_while_choosing_says_so_and_allows_another_try(open_client):
    class Switch(FakeLLM):
        on = True

        def chat_json(self, *args):
            return super().chat_json(*args) if self.on else Down().chat_json()
    explains = Switch([COMPARED, {"when": ""}])
    client = open_client(models=lambda: (FakeLLM([WISH, FULL, {"wants_insurance": False}]), FakeLLM([{"picks": [1]}]), FakeLLM([{"needs": []}, CAUTIONS]), explains), who="A")
    say(client)
    explains.on = False
    before = len(client.get("/api/chat").json()["messages"])
    down = client.post("/api/chat/choose", json={"product_id": "F-001"})
    assert (down.status_code, down.json()["detail"]) == (503, talking.SERVER_DOWN) and len(client.get("/api/chat").json()["messages"]) == before
    explains.on = True
    assert client.post("/api/chat/choose", json={"product_id": "F-001"}).status_code == 200


def test_second_message_waits_for_the_first(open_client):
    entered, leave = threading.Event(), threading.Event()

    class Slow:
        def chat_json(self, *_):
            entered.set()
            leave.wait(10)
            raise ConnectionError("꺼짐")
    client = open_client(models=lambda: (Slow(),) * 4, who="A")
    first = threading.Thread(target=say, args=(client,))
    first.start()
    assert entered.wait(10)
    try:
        assert client.get("/api/chat").json()["busy"] is True   # 새로 고친 화면이 답을 기다릴 수 있다
        for path, body in (("chat/say", {"text": "또"}), ("chat/choose", {"product_id": "F-001"}), ("chat/product", DEPOSIT)):
            assert client.post(f"/api/{path}", json=body).status_code == 409
    finally:
        leave.set()
        first.join()
    assert client.get("/api/chat").json()["busy"] is False


def test_new_product_is_only_for_this_talk(open_client):
    client = open_client(who="A")
    assert client.post("/api/chat/product", json=DEPOSIT).json() == {"name": "가상 든든 정기예금"}
    assert client.post("/api/chat/product", json={**DEPOSIT, "name": "  "}).status_code == 422
    client.post("/api/chat/product", json=DEPOSIT)
    talks = FileTalks("C-A", client.cookies[door.VISITOR])
    assert [p.product_id for p in talks.get(client.cookies[desk.CHAT]).state.added] == ["NEW-1", "NEW-2"]
    client.post("/api/chat/new")
    client.post("/api/chat/product", json=DEPOSIT)
    assert [p.product_id for p in talks.get(client.cookies[desk.CHAT]).state.added] == ["NEW-1"]


@pytest.mark.parametrize("text", ["", "   ", "가" * 1001])
def test_empty_or_too_long_words_are_refused(open_client, text):
    assert open_client(who="A").post("/api/chat/say", json={"text": text}).status_code == 422


# ---- 상품 목록: 가상 상품이나 실제 상품 ----

def test_without_an_index_the_products_are_fictional(monkeypatch):
    monkeypatch.delenv("PRODUCT_INDEX_PATH", raising=False)
    monkeypatch.delenv("PRODUCT_FILE", raising=False)
    shelf = open_catalog()
    assert len(shelf.products) == 12 and shelf.retriever is None


def test_with_an_index_the_real_products_are_searched(monkeypatch):
    fund = Product(product_id="A", category="증권", product_type="채권형", product_name="펀드", company="", risk_grade=5, description="발생한 손실은 투자자가 진다.")
    monkeypatch.setenv("PRODUCT_INDEX_PATH", "색인.npz")
    monkeypatch.setattr("app.catalog.open_retriever", lambda embedder: ([fund], "검색기"))
    shelf = open_catalog()
    assert (shelf.products, shelf.retriever) == ([fund], "검색기") and "AI Hub" in shelf.note


def test_with_a_product_file_the_disclosed_funds_are_searched(monkeypatch, tmp_path):
    """공시에서 만든 상품 파일. 몇십 개라 색인을 파일로 두지 않고 켤 때 만든다. AI Hub 색인이 함께 있어도 이쪽을 쓴다."""
    funds = [{"product_id": f"D-{n}", "category": "증권", "product_type": "채권형", "product_name": f"공시 펀드 {n}호", "company": "", "risk_grade": 5,
              "description": words, "details": {"환매수수료": "없음"}} for n, words in ((1, "국채 국채"), (2, "주식"))]
    path = tmp_path / "products.json"
    path.write_text(json.dumps(funds, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setenv("PRODUCT_FILE", str(path))
    monkeypatch.setenv("PRODUCT_INDEX_PATH", "색인.npz")
    monkeypatch.setattr("app.catalog.OllamaEmbedder", lambda client: FakeEmbedder(["국채", "주식"]))
    shelf = open_catalog()
    assert [p.product_name for p in shelf.products] == ["공시 펀드 1호", "공시 펀드 2호"] and shelf.products[0].details == {"환매수수료": "없음"}
    assert [p.product_id for p in shelf.retriever.top_k("주식", shelf.products, 1)] == ["D-2"] and "전자공시" in shelf.note


def test_main_page_says_where_the_products_come_from(open_client):
    assert FICTIONAL_NOTE in open_client().get("/").text
    real = TestClient(web.create_app(catalog=Catalog([], None, REAL_NOTE), door=door.PasswordDoor()))
    assert REAL_NOTE in real.get("/").text and FICTIONAL_NOTE not in real.get("/").text


def test_main_page_shows_whether_you_are_signed_in(open_client):
    """들어와 있어도 늘 "로그인"이라고 적혀 있어서, 로그인했는지 알 수 없었다."""
    client = open_client()
    assert ">로그인</a>" in client.get("/").text and "로그아웃" not in client.get("/").text
    client.post("/api/login", json=ACCOUNT["A"])
    assert ">로그아웃</button>" in client.get("/").text and ">로그인</a>" not in client.get("/").text
    client.post("/api/logout")
    assert ">로그인</a>" in client.get("/").text


def test_every_file_a_page_asks_for_is_served(open_client):
    """화면 파일이 하나라도 빠지면 배경이 까맣게 되거나 챗봇이 멈춘다."""
    client = open_client(who="A")
    todo, seen = ["/", "/login", "/profile", "/chat", "/privacy", "/survey", "/funds", "/notice", "/static/signin.html"], set()
    todo[1:2] = ["/static/login.html"]   # 로그인한 뒤에는 /login이 /chat으로 넘어간다
    while todo:
        path = todo.pop()
        if path in seen:
            continue
        seen.add(path)
        response = client.get(path)
        assert response.status_code == 200, path
        todo += re.findall(r"""["'(](/(?:static|fonts)/[\w./-]+)["')]""", response.text)
        todo += [f"{path.rpartition('/')[0]}/{name}" for name in re.findall(r"""["'`]\./([\w.-]+\.js)["'`]""", response.text)] if path.endswith(".js") else []
    assets = {f"/static/assets/{file.name}" for file in (pages.STATIC / "assets").iterdir()}
    assert assets and assets <= seen   # 아무도 부르지 않는 파일도 없다


def test_files_named_after_their_contents_are_kept_and_pages_are_not(open_client):
    """해시 이름이 붙은 파일은 1년 담아 두고, HTML은 담아 두지 않는다. 그래서 새로 올려도 옛 HTML이 새 파일과 섞이지 않는다."""
    client = open_client()
    kept = next((pages.STATIC / "assets").glob("*.js")).name
    said = lambda path: client.get(path).headers["cache-control"]  # noqa: E731
    assert said(f"/static/assets/{kept}") == "public, max-age=31536000, immutable"
    assert (said("/"), said("/login"), said("/static/chat.html"), said("/static/icon.svg")) == ("no-store", "no-store", "no-cache", "no-cache")


def test_scripts_go_out_compressed_and_the_answer_stream_does_not(open_client):
    """React는 압축하면 3분의 1이 된다. 답은 한 줄씩 바로 나가야 하므로 압축하려고 모으지 않는다."""
    client = open_client(who="A")
    react = next((pages.STATIC / "assets").glob("react-*.js"))
    got = client.get(f"/static/assets/{react.name}")
    assert got.headers["content-encoding"] == "gzip" and 0 < got.num_bytes_downloaded < react.stat().st_size / 2 and got.text == react.read_text(encoding="utf-8")
    font = next((pages.STATIC / "assets").glob("*.woff2"))   # 이미 압축된 것이다
    assert "content-encoding" not in client.get(f"/static/assets/{font.name}").headers
    assert "content-encoding" not in client.post("/api/chat/say", json={"text": "안녕하세요"}).headers


def test_answers_about_the_member_are_never_kept_by_the_browser(open_client):
    """화면이 미리 물어 둔 답을 브라우저가 담아 두면, 뒤로 갔을 때 옛 대화와 바꾸기 전 투자성향이 나온다."""
    client = open_client(who="A")
    for path in ("/api/me", "/api/survey", "/api/chat", "/api/demo"):
        assert client.get(path).headers["cache-control"] == "no-store", path
    assert client.post("/api/chat/say", json={"text": "안녕하세요"}).headers["cache-control"] == "no-store"
    assert open_client().get("/api/me").headers["cache-control"] == "no-store"   # 로그인하지 않았다는 답도


@pytest.mark.parametrize("page, first", [("login", "/api/demo"), ("profile", "/api/me"), ("survey", "/api/survey"), ("chat", "/api/chat")])
def test_the_first_answer_is_asked_for_while_the_script_is_on_its_way(open_client, page, first):
    """화면은 스크립트를 다 받은 뒤에야 움직인다. 그때 처음 물으면 느린 회선에서 그만큼 더 기다린다."""
    assert f'<link rel="preload" href="{first}" as="fetch" crossorigin>' in open_client().get(f"/static/{page}.html").text


def test_the_survey_tells_the_type_and_keeps_no_answers(open_client, tmp_path):
    client = open_client(who="D", confirm=False)
    questions = client.get("/api/survey").json()
    assert len(questions) == 11 and all(set(q) == {"text", "help", "many", "options"} for q in questions)   # 점수는 화면에 보내지 않는다
    careful = [[5], [0], [0], [0], [2], [0], [0], [2], [0], [0], [0]]
    result = client.post("/api/survey", json={"answers": careful}).json()
    assert (result["risk_type"], result["grades"]) == ("안정형", "6등급") and "원금" in result["why"] and result["about"]
    assert client.get("/api/me").json()["risk_type"] is None   # 결과를 보고 시작하기를 눌러야 저장된다
    assert client.post("/api/risk", json={"risk_type": result["risk_type"]}).json() == {"ok": True} and client.get("/api/chat").status_code == 200
    assert "연금" not in "".join(f.read_text(encoding="utf-8") for f in tmp_path.rglob("*.json"))


@pytest.mark.parametrize("answers", [[], [[0]] * 10, [[9]] * 11, "x", [[0, 1]] + [[0]] * 10])
def test_a_broken_survey_is_refused(open_client, answers):
    assert open_client(who="D", confirm=False).post("/api/survey", json={"answers": answers}).status_code == 422


def test_the_survey_is_for_those_who_signed_in(open_client):
    client = open_client()
    assert client.get("/survey", follow_redirects=False).headers["location"] == "/login"
    assert client.get("/api/survey").status_code == 401 and client.post("/api/survey", json={"answers": [[0]] * 11}).status_code == 401


def test_the_types_are_explained_the_same_way_everywhere(open_client):
    from rules.survey import ABOUT
    page = open_client(who="A").get("/profile").text
    for risk_type, words in ABOUT.items():
        assert f"<b>{risk_type}</b>{words}<" in page


@pytest.mark.parametrize("name", ["index", "login", "signin", "arrive", "profile", "chat", "privacy", "survey", "funds", "notice"])
def test_every_screen_carries_the_korean_name(open_client, name):
    """사이트 이름은 한글 "핀세이프"다. FinSafe Advisor는 프로젝트 이름이라 고객 화면에 나오지 않는다 (작성자 결정 2026-12-28)."""
    client = open_client()
    page = client.get(f"/static/{name}.html").text
    assert re.search("<title>[^<]*핀세이프</title>", page) and "FinSafe" not in page
    logo = re.search('class="brand"[^>]*><img src="([^"]+)"[^>]*alt=""[^>]*>핀세이프<', page)   # 로고 옆의 이름은 글자다. 그래서 그림의 이름은 비워 둔다
    assert logo and client.get(logo[1]).headers["content-type"] == "image/svg+xml"


def test_screens_look_like_a_real_service(open_client):
    """자료에는 "가상"을 붙여 두지만, 고객이 보는 화면에는 나오지 않는다 (작성자 결정 2026-12-25)."""
    client = open_client(who="A")
    screens = [client.get(path).text for path in ("/", "/static/login.html", "/static/signin.html", "/profile", "/chat", "/privacy", "/survey", "/funds", "/notice")] + [client.get("/api/survey").text, client.get("/api/funds").text]
    later = [file.read_text(encoding="utf-8") for file in (pages.STATIC.parents[1] / "web/src").rglob("*.jsx")]   # 누른 뒤에야 나오는 글은 HTML에 없다
    assert any("결과 보기" in words for words in later)
    shown = [open_catalog().note, *(f"{p.product_name} {p.company}" for p in open_catalog().products), *(a["label"] for a in demo_accounts())]
    for words in screens + later + shown:
        assert not re.search("가상|체험|수업", words), words[:80]
    assert "실제로 판매하는 상품이 아닙니다" in screens[0]   # 진짜 금융회사로 오해하지 않게 맨 아래 한 줄은 남긴다


def test_the_waiting_words_follow_the_steps():
    """화면은 끝난 단계의 이름을 보고 다음에 하는 일을 말한다. 단계의 이름만 바꾸면 말이 멈춘다."""
    from app.steps import TITLES
    doing = re.search(r"const DOING = \{(.*?)\};", (pages.STATIC.parents[1] / "web/src/chat/Living.jsx").read_text(encoding="utf-8"), re.S)[1]
    named = re.findall(r"'([^']+)': '", doing)
    assert named and set(named) <= set(TITLES.values())


def test_new_product_that_cannot_be_searched_is_refused(open_client, monkeypatch):
    client = open_client(who="A")
    monkeypatch.setattr(desk.Chat, "add_product", lambda self, product: (_ for _ in ()).throw(SearchError("꺼짐")))
    assert client.post("/api/chat/product", json=DEPOSIT).status_code == 503
    assert client.get("/api/chat").json()["busy"] is False   # 실패해도 다음 말을 할 수 있다


def test_talks_about_real_products_are_kept_apart(monkeypatch):
    """가상 상품으로 켠 공개용 화면의 지난 상담에 실제 상품 이름이 나오면 안 된다."""
    monkeypatch.setattr("uvicorn.run", lambda *a, **k: None)
    monkeypatch.setattr(web, "create_app", lambda **_: None)
    monkeypatch.setattr(web, "load_env", lambda: None)
    monkeypatch.setenv("DECISION_LOG_DIR", "x")   # 끝나면 되돌리게
    monkeypatch.delenv("DECISION_LOG_DIR")
    monkeypatch.delenv("PRODUCT_INDEX_PATH", raising=False)
    monkeypatch.delenv("PRODUCT_FILE", raising=False)
    web.main()
    assert "DECISION_LOG_DIR" not in web.os.environ
    monkeypatch.setenv("PRODUCT_FILE", "공시.json")
    web.main()
    assert web.os.environ["DECISION_LOG_DIR"] == "logs/disclosed"
    monkeypatch.delenv("DECISION_LOG_DIR")
    monkeypatch.delenv("PRODUCT_FILE")
    monkeypatch.setenv("PRODUCT_INDEX_PATH", "색인.npz")
    web.main()
    assert web.os.environ["DECISION_LOG_DIR"] == "logs/real"



def test_each_model_can_be_set_on_its_own(monkeypatch):
    monkeypatch.setattr("ollama.Client", lambda **_: None)
    for name in ("OLLAMA_MODEL", "RECOMMEND_MODEL", "JUDGE_MODEL", "EXPLAIN_MODEL"):
        monkeypatch.delenv(name, raising=False)
    assert len({llm.model for llm in web._models()}) == 1   # 따로 정하지 않으면 모두 같은 모델이다
    monkeypatch.setenv("RECOMMEND_MODEL", "고르는 모델")
    monkeypatch.setenv("EXPLAIN_MODEL", "설명하는 모델")
    reads, picks, judges, explains = [llm.model for llm in web._models()]
    assert (picks, explains) == ("고르는 모델", "설명하는 모델") and reads == judges


def test_the_steps_go_with_the_answer_not_with_the_question_asked_again(open_client):
    """이해 확인 중에 물으면 답과 질문이 함께 나간다. 확인 과정은 답의 것이다."""
    ask = {"kind": "상품 질문", "product_number": 1}
    models = (FakeLLM([WISH, FULL, {"wants_insurance": False}, ask]), FakeLLM([{"picks": [1]}]), FakeLLM([{"needs": []}, CAUTIONS]),
              FakeLLM([COMPARED, {"when": ""}, {"choice": 0}, {"where": "답할 수 없음", "sentences": []}, {"found": "답할 것이 아님", "text": ""}, {"sentences": []}]))
    client = open_client(models=lambda: models, who="A")
    say(client)
    client.post("/api/chat/choose", json={"product_id": "F-001"})
    answer, again = say(client, "오를까요?")[-1]["messages"]
    assert [s["title"] for s in answer["steps"]] == ["답변"] and again["options"] and again["steps"] == []


def test_main_page_tells_what_the_service_does_now(open_client):
    """추천 이유를 쓰고 다시 읽어 고치는 일은 없어졌다. 하지 않는 일을 한다고 적으면 안 된다."""
    page = open_client().get("/").text
    for gone in ("AI가 쓴 문장마다", "한 번 더 확인하는", "다시 읽고", "처음 쓴 문장", "고쳤는지", "추천 이유"):
        assert gone not in page, gone
    for now in ("금융상품 추천 AI", "투자성향에 맞는 상품", "언제 손실이 나는지", "금융회사에 확인할", "11개 문항"):
        assert now in page, now


def test_choosing_never_shows_a_raw_error(open_client):
    """JSON이 아닌 답을 읽다 난 오류(ValueError)의 영어 글이 고객에게 그대로 보였다."""
    class Html(FakeLLM):
        def chat_json(self, *args):
            return super().chat_json(*args) if self.responses else json.loads("<!doctype html>")
    client = open_client(models=lambda: (FakeLLM([WISH, FULL, {"wants_insurance": False}]), FakeLLM([{"picks": [1]}]), FakeLLM([{"needs": []}, CAUTIONS]), Html([COMPARED])), who="A")
    say(client)
    got = client.post("/api/chat/choose", json={"product_id": "F-001"})
    assert (got.status_code, got.json()["detail"]) == (503, talking.SERVER_DOWN)


def test_a_wrong_address_shows_a_page(open_client):
    """주소를 잘못 치면 {"detail":"Not Found"}가 그대로 보였다."""
    client = open_client()
    got = client.get("/chatt")
    assert got.status_code == 404 and "text/html" in got.headers["content-type"] and 'href="/"' in got.text
    assert client.get("/api/nope").json() == {"detail": "Not Found"}


def test_the_search_reaches_the_talk_but_not_one_that_is_only_read(customer_by_id):
    search = lambda query: []   # noqa: E731
    table = desk.Desk(door.PasswordDoor(), open_catalog(), lambda: (FakeLLM([]),) * 4, search)
    assert table.seat(customer_by_id["C-A"]).search is search and table.seat(customer_by_id["C-A"], reading=True).search is None


def test_privacy_tells_about_the_search_company_and_nothing_we_no_longer_do(open_client):
    page = open_client().get("/privacy").text
    assert "Keenable" in page and "검색어" in page
    assert "이용 횟수" not in page   # 하루 제한을 없앤 뒤에도 횟수를 적는다고 남아 있었다


def test_privacy_says_where_the_ai_runs(open_client):
    page = open_client().get("/privacy").text
    assert "Modal" in page and "미국" in page and "7일" in page   # 어느 회사에, 어느 나라로, 얼마 동안
    assert not any(old in page for old in ("학원의 서버", "ngrok", "운영자의 컴퓨터", "운영자 컴퓨터"))   # 노트북을 거치던 때의 말
