"""구글로 들어온 회원의 처음부터 끝까지. 기억을 가진 가짜 Supabase와 가짜 모델로 돌린다."""
import json
import re
import threading
from datetime import timedelta
from urllib.parse import parse_qs, urlsplit

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from agents.llm import FakeLLM  # noqa: E402
from app import desk, talking, web  # noqa: E402
from app import door as d  # noqa: E402
from app.supabase import Supabase, Unreachable  # noqa: E402
from search.embedder import SearchError  # noqa: E402
from fake_supabase import CLIENT, KEY, URL, FakeSupabase  # noqa: E402
from test_web import ACCOUNT, CAUTIONS, COMPARED, DEPOSIT, FULL, LOSS, WISH, Down, past, say  # noqa: E402

SITE = "http://testserver"
FIRST = "노후 자금 3천만 원을 3년 맡기고 싶어요"


def models():
    return FakeLLM([WISH, FULL, {"wants_insurance": False}]), FakeLLM([{"picks": [1]}]), FakeLLM([{"needs": []}, CAUTIONS]), FakeLLM([COMPARED, {"when": ""}])


@pytest.fixture
def fake():
    return FakeSupabase()


@pytest.fixture
def site(fake):
    def build(make=models, address=SITE):
        return web.create_app(make, door=d.GoogleDoor(Supabase(URL, KEY, fake.http), CLIENT, address))
    return build


def sign_in(fake, client, name="김회원"):
    return arrive(client, fake.google(goes(client, "/auth/google"), name))


def arrive(client, back):
    """구글에서 돌아온 화면(arrive.html)이 하는 일. # 뒤의 것을 서버에 낸다."""
    page, _, after = back.partition("#")
    assert client.get(page).status_code == 200
    return client.post("/auth/callback", json={k: v[0] for k, v in parse_qs(after).items() if k in ("id_token", "error")})


@pytest.fixture
def member(fake, site):
    """구글로 들어와 투자성향을 고르고 상담을 연 회원."""
    def build(name="김회원", app=None, risk="안정형"):
        client = TestClient(app or site())
        assert sign_in(fake, client, name).json() == {"to": "/profile"}
        if risk:
            assert client.post("/api/risk", json={"risk_type": risk}).status_code == 200
        return client
    return build


def goes(client, page):
    return client.get(page, follow_redirects=False).headers.get("location")


def kept_by_browser(client):
    return {name for name in client.cookies if name.startswith("finsafe_")}


# ---- 들어오기 ----

def test_from_google_to_the_summary(member, fake):
    client = member(risk=None)
    me = client.get("/api/me").json()
    assert (me["label"], me["risk_type"], me["state"], me["member"]) == ("김회원", None, "없음", True)
    assert goes(client, "/login") == "/chat" and goes(client, "/chat") == "/profile" and client.get("/api/chat").status_code == 403
    assert client.post("/api/risk", json={"risk_type": "안정형"}).json() == {"ok": True}
    [row] = fake.tables["profiles"]
    assert (row["risk_type"], row["diagnosed_on"]) == ("안정형", d.today().isoformat())
    assert client.get("/chat", follow_redirects=False).status_code == 200
    assert say(client)[-1]["messages"][0]["cards"][0]["product_id"] == "F-001"
    client.post("/api/chat/choose", json={"product_id": "F-001"})
    summary = say(client, "아니요, 원금을 잃을 수 있습니다")[-1]["messages"][-1]["summary"]
    assert (summary["product_id"], summary["understood"]) == ("F-001", "확인함")


def test_main_page_shows_whether_the_member_is_signed_in(member, monkeypatch):
    client = member()
    assert ">로그아웃</button>" in client.get("/").text
    client.post("/api/logout")
    assert ">로그인</a>" in client.get("/").text

    def off(*_):
        raise Unreachable("꺼짐")
    monkeypatch.setattr(d.GoogleDoor, "who", off)   # Supabase에 닿지 않아도 첫 화면은 열린다
    assert client.get("/").status_code == 200 and ">로그인</a>" in client.get("/").text


def test_only_the_five_risk_types_can_be_chosen(member):
    client = member(risk=None)
    for wrong in ("아무거나", "", None):
        assert client.post("/api/risk", json={"risk_type": wrong}).status_code == 422
    assert client.get("/api/me").json()["risk_type"] is None


def test_the_keys_cannot_be_read_by_a_script_and_travel_only_by_https(fake, site):
    for address, secure in ((SITE, False), ("https://testserver", True)):
        client = TestClient(site(address=address), base_url=address)
        asked = client.get("/auth/google", follow_redirects=False)
        done = arrive(client, fake.google(asked.headers["location"]))
        chosen = client.post("/api/risk", json={"risk_type": "안정형"})
        cookies = [c.lower() for r in (asked, done, chosen) for c in r.headers.get_list("set-cookie") if "max-age=0" not in c.lower()]
        assert len(cookies) == 4   # 무작위 값, 열쇠 둘, 상담 번호
        assert all("httponly" in c and "samesite=lax" in c and ("secure" in c) == secure for c in cookies)
        assert client.get("/auth/callback").headers["cache-control"] == "no-store"


def test_a_login_link_made_by_someone_else_does_not_work(fake, site):
    """남이 자기 계정으로 받은 주소를 보내 누르게 해도, 그 사람의 계정으로 들어가지지 않는다."""
    stranger, victim = TestClient(site()), TestClient(site())
    link = fake.google(goes(stranger, "/auth/google"), "나쁜 사람")
    asked = len(fake.requests)
    assert arrive(victim, link).json() == {"to": "/login?again"} and victim.get("/api/me").status_code == 401
    assert len(fake.requests) == asked   # 로그인을 시작하지 않은 브라우저면 Supabase에 묻지도 않는다
    victim.get("/auth/google", follow_redirects=False)   # 마침 로그인하던 중이어도
    assert arrive(victim, link).json() == {"to": "/login?again"} and victim.get("/api/me").status_code == 401


def test_the_link_is_refused_even_if_supabase_stops_checking(fake, site):
    """Supabase 화면에서 "Skip nonce checks"가 켜져도, 우리 서버가 스스로 막는다."""
    fake.skip_nonce = True
    stranger, victim = TestClient(site()), TestClient(site())
    link = fake.google(goes(stranger, "/auth/google"), "나쁜 사람")
    victim.get("/auth/google", follow_redirects=False)
    assert arrive(victim, link).json() == {"to": "/login?again"} and victim.get("/api/me").status_code == 401


def test_a_failed_login_keeps_who_is_signed_in(fake, site, member):
    """남이 보낸 링크를 눌렀다고 로그아웃되거나 하던 상담이 사라지지 않는다."""
    client, stranger = member(), TestClient(site())
    say(client)
    before = kept_by_browser(client)
    assert arrive(client, fake.google(goes(stranger, "/auth/google"), "나쁜 사람")).json() == {"to": "/login?again"}
    assert kept_by_browser(client) == before and client.get("/api/me").json()["label"] == "김회원" and len(client.get("/api/chat").json()["messages"]) == 3


@pytest.mark.parametrize("body", [{}, {"error": "access_denied"}, {"id_token": ""}, {"id_token": "x"}])
def test_a_login_that_did_not_finish_goes_back_to_the_login_page(site, body):
    client = TestClient(site())
    client.get("/auth/google", follow_redirects=False)
    assert client.post("/auth/callback", json=body).json() == {"to": "/login?again"} and kept_by_browser(client) == set()


def test_the_page_that_google_returns_to_takes_the_token_out_of_the_address(site):
    """주소창과 뒤로 가기에 ID 토큰이 남지 않게, 서버에 내기 전에 지운다."""
    page = TestClient(site()).get("/auth/callback").text
    assert page.index("replaceState") < page.index("fetch(") and "location.replace" in page


def test_the_login_starts_at_the_address_it_comes_back_to(site):
    """127.0.0.1로 열고 localhost로 돌아오면 무작위 값 쿠키가 따라오지 않는다. 시작하기 전에 옮긴다."""
    client = TestClient(site(), base_url="http://127.0.0.1:7860")
    moved = goes(client, "/auth/google")
    assert moved == f"{SITE}/auth/google?moved" and kept_by_browser(client) == set()
    assert urlsplit(goes(client, "/auth/google?moved")).netloc == "accounts.google.com"   # 주소를 잘못 알아도 끝없이 돌지 않는다


def test_the_old_login_is_closed_when_google_is_open(site):
    client = TestClient(site())
    assert client.get("/api/demo").status_code == 404 and client.post("/api/login", json=ACCOUNT["A"]).status_code == 404
    page = client.get("/login").text
    assert "Google로 계속하기" in page and "비밀번호" not in page


# ---- 이어 가기 ----

def test_the_talk_goes_on_when_the_server_forgets_everything(member, site):
    """버셀은 요청마다 다른 서버가 답할 수 있다."""
    shared = models()
    client = member(app=site(lambda: shared))
    say(client)
    fresh = TestClient(site(lambda: shared), cookies=client.cookies)
    before = client.get("/api/chat").json()
    assert fresh.get("/api/chat").json() == before and len(before["messages"]) == 3 and before["messages"][-1]["steps"]
    assert fresh.post("/api/chat/choose", json={"product_id": "F-001"}).json()["messages"][-1]["options"]


def test_past_talks_are_seen_on_every_device_of_the_member_only(member, site):
    app = site()
    client = member(app=app)
    say(client)
    chat_id = client.cookies[desk.CHAT]
    assert past(client) == []
    client.post("/api/chat/new")
    phone = member(app=app)
    for device in (client, phone):
        [talk] = past(device)
        assert (talk["chat_id"], talk["title"]) == (chat_id, FIRST) and device.get(f"/api/talks/{chat_id}").json()["messages"][-1]["cards"]
    other = member("다른 회원", app=app)
    assert past(other) == [] and other.get(f"/api/talks/{chat_id}").status_code == 404


def test_a_past_talk_goes_on_and_is_deleted_on_every_device(member, site):
    app = site()
    client = member(app=app)
    say(client)
    chat_id = client.cookies[desk.CHAT]
    client.post("/api/chat/new")
    phone, other = member(app=app), member("다른 회원", app=app)
    assert phone.post(f"/api/talks/{chat_id}/open").json() == {"ok": True}
    assert phone.post("/api/chat/choose", json={"product_id": "F-001"}).json()["messages"][-1]["options"]
    assert [other.post(f"/api/talks/{chat_id}/{what}").status_code for what in ("open", "delete")] == [404, 404]
    assert client.post(f"/api/talks/{chat_id}/delete").json() == {"ok": True}
    assert past(client) == [] and len(phone.get("/api/chat").json()["messages"]) == 1


def test_the_number_of_someone_elses_talk_opens_nothing(member, site, fake):
    app = site()
    mine = member(app=app)
    say(mine)
    chat_id, before = mine.cookies[desk.CHAT], json.dumps(fake.tables["talks"], sort_keys=True)
    thief = member("도둑", app=app)
    thief.cookies.set(desk.CHAT, chat_id, domain="testserver.local", path="/")
    assert FIRST not in thief.get("/api/chat").text
    assert thief.post("/api/chat/say", json={"text": "덮어쓰기"}).status_code == 409
    assert thief.post("/api/chat/choose", json={"product_id": "F-001"}).status_code == 409
    assert json.dumps(fake.tables["talks"], sort_keys=True) == before


def test_only_one_answer_is_made_at_a_time_and_a_reload_shows_what_was_said(member, site):
    entered, leave = threading.Event(), threading.Event()

    class Slow:
        def chat_json(self, *_):
            entered.set()
            leave.wait(10)
            raise ConnectionError("꺼짐")
    app = site(lambda: (Slow(),) * 4)
    client = member(app=app)
    tab = TestClient(app, cookies=client.cookies)
    first = threading.Thread(target=say, args=(client,))
    first.start()
    assert entered.wait(10)
    try:
        view = tab.get("/api/chat").json()
        assert (view["busy"], view["pending"]) == (True, FIRST)
        for path, body in (("say", {"text": "또"}), ("choose", {"product_id": "F-001"}), ("product", DEPOSIT)):
            assert tab.post(f"/api/chat/{path}", json=body).status_code == 409
    finally:
        leave.set()
        first.join()
    view = tab.get("/api/chat").json()
    assert (view["busy"], view["pending"], len(view["messages"])) == (False, None, 1)   # 답하지 못했으면 말하기 전 그대로다


def test_a_late_failure_does_not_erase_the_newer_answer(member, site, monkeypatch):
    """첫 답이 5분을 넘겨 다음 말이 처리된 뒤에야 실패했다. 상담을 처음으로 되돌리면 안 된다."""
    entered, leave = threading.Event(), threading.Event()

    class SlowOnce(FakeLLM):
        first = True

        def chat_json(self, *args):
            if self.first:
                self.first = False
                entered.set()
                leave.wait(10)
                raise ConnectionError("꺼짐")
            return super().chat_json(*args)
    _, *others = models()
    client = member(app=site(lambda: (SlowOnce([WISH, FULL, {"wants_insurance": False}]), *others)))
    monkeypatch.setattr("app.talks.BUSY_FOR", timedelta(seconds=-1))   # 잡자마자 끝난 차례가 된다
    tab = TestClient(client.app, cookies=client.cookies)
    slow = threading.Thread(target=say, args=(client, "느린 말"))
    slow.start()
    assert entered.wait(10)
    try:
        assert say(tab)[-1]["type"] == "done"
    finally:
        leave.set()
        slow.join()
    messages = tab.get("/api/chat").json()["messages"]
    assert [m["text"] for m in messages if m["role"] == "고객"] == [FIRST] and messages[-1]["cards"]


def test_a_talk_that_cannot_be_read_does_not_lock_the_member_out(member, fake):
    client = member()
    say(client)
    fake.tables["talks"][0]["state"] = {"옛": "모양"}
    assert client.get("/api/chat").status_code == 403   # 투자성향을 확인하는 화면으로 가고, 거기서 새 상담이 열린다
    assert client.post("/api/profile", json={"unchanged": True}).json() == {"ok": True} and client.get("/api/chat").status_code == 200
    [old] = past(client)
    assert client.get(f"/api/talks/{old['chat_id']}").status_code == 404


def test_reading_a_talk_with_an_added_product_does_not_need_the_search_model(member, fake):
    from app.catalog import Catalog, open_catalog

    class Search:
        works = True

        def plus(self, product):
            if not self.works:
                raise SearchError("꺼짐")
            return self
    search = Search()
    client = member(app=web.create_app(models, Catalog(open_catalog().products, search, ""), d.GoogleDoor(Supabase(URL, KEY, fake.http), CLIENT, SITE)))
    assert client.post("/api/chat/product", json=DEPOSIT).status_code == 200
    search.works = False
    assert client.get("/api/chat").status_code == 200
    assert say(client)[-1] == {"type": "error", "text": talking.SERVER_DOWN} and client.post("/api/chat/product", json=DEPOSIT).status_code == 503
    assert client.get("/api/chat").json()["busy"] is False   # 말하기는 안 되지만 차례를 붙들고 있지 않는다


# ---- 투자성향 ----

def test_changing_the_risk_type_starts_a_new_talk_everywhere(member, site):
    app = site()
    client = member(app=app, risk="공격투자형")
    phone = member(app=app, risk=None)
    phone.post("/api/profile", json={"unchanged": True})
    say(phone)
    client.post("/api/risk", json={"risk_type": "안정형"})
    assert client.get("/api/chat").json()["messages"][-1]["cards"] == []
    for ask in (lambda: phone.get("/api/chat"), lambda: phone.post("/api/chat/choose", json={"product_id": "F-001"}), lambda: phone.post("/api/chat/say", json={"text": "또"})):
        assert ask().status_code == 403   # 예전 성향으로 권한 상품을 고르지 못한다
    assert phone.post("/api/profile", json={"unchanged": True}).json() == {"ok": True}   # 바뀐 성향을 확인하면 새 상담이 열린다
    assert [len(phone.get("/api/chat").json()["messages"]), len(past(phone))] == [1, 1]


def test_a_talk_under_another_risk_type_can_be_read_but_not_gone_on(member):
    client = member(risk="공격투자형")
    say(client)
    old = client.cookies[desk.CHAT]
    client.post("/api/risk", json={"risk_type": "안정형"})
    now = client.cookies[desk.CHAT]
    assert client.post(f"/api/talks/{old}/open").json() == {"ok": False, "text": talking.OTHER_RISK}
    assert client.cookies[desk.CHAT] == now != old and len(client.get(f"/api/talks/{old}").json()["messages"]) == 3
    assert client.post(f"/api/talks/{old}/delete").json() == {"ok": True} and past(client) == []


def test_confirming_again_keeps_the_talk(member, site):
    client = member()
    say(client)
    client.post("/api/profile", json={"unchanged": True})
    assert len(client.get("/api/chat").json()["messages"]) == 3


def test_a_member_who_comes_back_confirms_and_an_old_diagnosis_is_chosen_again(member, site, fake):
    app = site()
    member(app=app)
    again = member(app=app, risk=None)
    assert again.get("/api/me").json()["state"] == "있음" and goes(again, "/chat") == "/profile"
    assert again.post("/api/profile", json={"unchanged": True}).json() == {"ok": True} and again.get("/api/chat").status_code == 200
    fake.tables["profiles"][0]["diagnosed_on"] = "2025-01-01"
    assert again.get("/api/me").json()["state"] == "기한 지남" and again.get("/api/chat").status_code == 403
    assert again.post("/api/profile", json={"unchanged": True}).json()["ok"] is False
    again.post("/api/risk", json={"risk_type": "안정추구형"})
    assert again.get("/api/chat").status_code == 200 and len(fake.tables["profiles"]) == 1


# ---- 열쇠가 끝났을 때와 Supabase가 안 될 때 ----

def test_an_ending_key_is_renewed_without_signing_out(member, site, fake):
    client = member()
    old = client.cookies[d.ACCESS]
    fake.life = 30   # 새로 받은 열쇠도 곧 끝난다
    client.cookies.set(d.ACCESS, old.replace("sig", "x"), domain="testserver.local", path="/")   # 못 쓰게 된 열쇠
    lines = client.post("/api/chat/say", json={"text": FIRST})   # 조금씩 보내는 답에도 새 쿠키가 실린다
    assert json.loads(lines.text.splitlines()[-1])["type"] == "done" and d.ACCESS in lines.headers["set-cookie"]
    newer = client.cookies[d.ACCESS]
    assert newer != old and client.get("/api/chat").status_code == 200 and client.cookies[d.ACCESS] != newer   # 10분 안에 끝날 열쇠는 미리 바꾼다


def test_keys_that_cannot_be_renewed_sign_the_member_out(member, fake):
    client = member()
    fake.access.clear(), fake.refresh_tokens.clear()
    assert client.get("/api/chat").status_code == 401 and not kept_by_browser(client) & {d.ACCESS, d.REFRESH}
    assert goes(client, "/chat") == "/login" and client.get("/login", follow_redirects=False).status_code == 200


def test_why_a_login_failed_is_written_for_the_operator(fake, site, capsys):
    client = TestClient(site())
    other_app = fake.google(goes(client, "/auth/google").replace(CLIENT, "2-other.apps.googleusercontent.com"))
    arrive(client, other_app)
    client.get("/auth/google", follow_redirects=False)
    client.post("/auth/callback", json={"error": "access_denied\n가짜 줄"})
    out = capsys.readouterr().out
    assert "Unacceptable audience" in out and "access_denied" in out and out.count("\n") == 2   # 줄바꿈을 넣어도 기록이 갈라지지 않는다
    assert other_app.split("#id_token=")[1].split("&")[0] not in out   # 까닭만 남기고 토큰은 남기지 않는다


def test_opening_the_talk_asks_supabase_as_little_as_it_can(member, fake):
    """버셀에서 Supabase까지 요청마다 다녀온다. 화면을 여는 데 회원 확인은 화면과 대화에서 한 번씩, 상담과 지난 상담은 한 번씩만 읽는다."""
    client = member()
    say(client)
    before = len(fake.requests)
    assert client.get("/chat").status_code == 200
    got = client.get("/api/chat").json()
    assert len(fake.requests) - before == 4
    assert (got["me"]["label"], got["me"]["member"], got["talks"]) == ("김회원", True, [])


def test_the_talk_is_shown_even_if_past_talks_cannot_be_read(member, monkeypatch):
    """지난 상담의 목록 하나 때문에 지금 하는 상담까지 못 보게 하지 않는다."""
    from app.supabase import Unreachable
    from app.talks import SupabaseTalks
    client = member()
    say(client)
    monkeypatch.setattr(SupabaseTalks, "past", lambda *_, **__: (_ for _ in ()).throw(Unreachable(503)))
    got = client.get("/api/chat")
    assert (got.status_code, got.json()["busy"], got.json()["talks"]) == (200, False, None) and len(got.json()["messages"]) == 3


def test_past_talks_are_not_read_again_while_the_answer_is_made(member, fake):
    client = member()
    say(client)
    fake.tables["talks"][0].update(busy_until="2999-01-01T00:00:00+00:00", pending="기다리는 말")
    before = len(fake.requests)
    got = client.get("/api/chat").json()
    assert (got["busy"], got["pending"], got["talks"]) == (True, "기다리는 말", None) and len(fake.requests) - before == 2


def test_when_supabase_is_away_nobody_is_signed_out(member, fake):
    client = member()
    fake.down = True
    for ask in (lambda: client.get("/api/me"), lambda: client.get("/api/chat"), lambda: client.post("/api/chat/say", json={"text": FIRST}), lambda: client.post("/api/leave")):
        answer = ask()
        assert (answer.status_code, answer.json()["detail"]) == (503, web.MEMBERS_DOWN)
    assert client.get("/chat", follow_redirects=False).status_code == 200   # 화면은 열리고, 그 안에서 까닭을 말한다
    fake.down = False
    assert client.get("/api/chat").status_code == 200


def test_an_answer_that_could_not_be_saved_is_not_shown(member, site, fake):
    class Cut(FakeLLM):
        """마지막 답을 만드는 동안 Supabase가 끊긴다."""
        def chat_json(self, *args):
            fake.down = True
            return super().chat_json(*args)
    reads, picks, judges, _ = models()
    client = member(app=site(lambda: (reads, picks, judges, Cut([COMPARED]))))
    assert say(client)[-1] == {"type": "error", "text": talking.SERVER_DOWN}
    fake.down = False
    assert fake.tables["talks"][0]["state"]["messages"][1:] == []


# ---- 나가기 ----

def test_logout_takes_everything_from_the_browser(member, fake):
    client = member()
    say(client)
    refresh = client.cookies[d.REFRESH]
    client.post("/api/logout")
    assert kept_by_browser(client) == set() and client.get("/api/me").status_code == 401 and refresh not in fake.refresh_tokens
    assert len(fake.tables["talks"]) == 1   # 상담은 남아서 다시 들어오면 보인다


def test_logout_works_even_when_supabase_is_away(member, fake):
    client = member()
    fake.down = True
    assert client.post("/api/logout").status_code == 200 and kept_by_browser(client) == set()


def test_leaving_erases_everything_and_coming_back_is_a_new_member(member, site, fake):
    app = site()
    client, other = member(app=app), member("다른 회원", app=app)
    say(client)
    client.post("/api/chat/new")
    assert client.post("/api/leave").status_code == 200 and kept_by_browser(client) == set()
    assert [u["name"] for u in fake.users.values()] == ["다른 회원"] and fake.tables["talks"] == [] and len(fake.tables["profiles"]) == 1
    again = member(app=app, risk=None)
    assert again.get("/api/me").json()["state"] == "없음" and other.get("/api/me").status_code == 200


def test_a_device_left_behind_after_leaving_goes_to_the_login_page(member, site, fake):
    """탈퇴한 뒤에도 다른 기기의 토큰은 한 시간쯤 통한다. 같은 화면을 돌게 두지 않는다."""
    app = site()
    phone, computer = member(app=app), member(app=app, risk=None)
    computer.post("/api/leave")
    assert phone.get("/api/me").json()["state"] == "없음" and phone.get("/api/chat").status_code == 403
    assert phone.post("/api/risk", json={"risk_type": "안정형"}).status_code == 401 and not kept_by_browser(phone) & {d.ACCESS, d.REFRESH}
    assert goes(phone, "/profile") == "/login" and phone.get("/login", follow_redirects=False).status_code == 200
    assert fake.tables == {"profiles": [], "talks": []}


def test_signing_in_as_someone_else_does_not_carry_the_talk_over(member, site, fake):
    client = member()
    say(client)
    sign_in(fake, client, "다른 회원")
    assert desk.CHAT not in client.cookies and client.get("/api/me").json()["label"] == "다른 회원"


def test_the_privacy_page_tells_what_is_kept(site):
    page = TestClient(site()).get("/privacy").text
    for words in ("투자성향", "상담", "이름", "이메일", "Supabase", "구글", "탈퇴"):
        assert words in page, words
    assert not re.search("가상|체험|수업", page)


# ---- 하루에 쓸 수 있는 횟수 ----

def test_each_word_and_choice_is_counted_and_reading_is_not(member, fake):
    client = member()
    client.get("/profile"), client.get("/api/me"), client.get("/chat"), client.get("/api/chat")
    assert fake.counted == 0
    say(client, FIRST)
    assert fake.counted == 1
    client.post("/api/chat/choose", json={"product_id": "F-001"})
    assert fake.counted == 2


def test_after_the_last_use_the_model_is_not_called_and_the_talk_stays(member, fake):
    client = member()
    say(client, FIRST)
    before, fake.enough = client.get("/api/chat").json(), True
    for path, body in (("say", {"text": "수수료는 얼마인가요?"}), ("choose", {"product_id": "F-001"})):
        refused = client.post(f"/api/chat/{path}", json=body)
        assert refused.status_code == 429 and refused.json() == {"detail": desk.ENOUGH}
    assert client.get("/api/chat").json() == before   # 답을 만드는 중으로 남거나 말이 더해지지 않는다
