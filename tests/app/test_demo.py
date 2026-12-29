"""시연 단추. 배포한 사이트(relay) → 문지기(gate) → 노트북의 시연 서버(demo)가 이어지는지 끝에서 끝까지 본다."""
import json
import re

import httpx
import pytest

pytest.importorskip("fastapi")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from agents.llm import FakeLLM  # noqa: E402
from app import demo, gate, relay  # noqa: E402
from app.catalog import open_catalog  # noqa: E402

KEY, SITE = "k" * 43, "https://finsafe.example.app"


def through(app):
    return lambda: httpx.AsyncClient(transport=httpx.ASGITransport(app=app))


@pytest.fixture
def site(monkeypatch, tmp_path):
    """site(models): 사이트에 온 새 브라우저. 시연이 아닌 주소는 "원래 사이트"라고 답한다."""
    monkeypatch.setenv("DECISION_LOG_DIR", str(tmp_path))
    monkeypatch.setenv("DEMO_NAME", "홍길동")
    seen = []

    def build(models=lambda: (FakeLLM([]),) * 4, key=KEY, on=True):
        laptop = demo.create_demo(make_models=models, catalog=open_catalog())

        async def heard(scope, receive, send):
            seen.append(scope)
            if not on:
                raise httpx.ConnectError("꺼짐")
            await laptop(scope, receive, send)
        guarded = gate.create_gate(KEY, "http://model", site="http://laptop", http=through(heard)())
        public = FastAPI()
        public.get("/{path:path}")(lambda path: {"원래 사이트": path})
        return lambda: TestClient(relay.Relay(public, "http://gate", key, through(guarded)), base_url=SITE)
    build.seen = seen
    return build


def test_one_press_opens_a_talk_on_the_laptop(site):
    client = site()()
    assert client.get("/chat").json() == {"원래 사이트": "chat"}   # 누르기 전에는 원래 사이트다
    pressed = client.get("/demo", follow_redirects=False)
    assert (pressed.status_code, pressed.headers["location"]) == (303, "/chat")
    assert all("secure" in c.lower() and "httponly" in c.lower() for c in pressed.headers.get_list("set-cookie"))
    talk = client.get("/api/chat").json()
    assert (talk["me"]["label"], talk["me"]["risk_type"], talk["me"]["member"]) == ("홍길동", "안정추구형", False)
    assert "text/html" in client.get("/chat").headers["content-type"]


def test_the_steps_come_one_by_one_through_the_site(site):
    wish = {"kind": "그 밖", "product_number": None}
    client = site(lambda: (FakeLLM([wish]), FakeLLM([]), FakeLLM([]), FakeLLM([{"sentences": []}])))()
    client.get("/demo")
    with client.stream("POST", "/api/chat/say", json={"text": "안녕"}) as got:
        lines = [json.loads(line) for line in got.iter_lines()]
    assert got.headers["content-type"].startswith("application/x-ndjson") and lines[-1]["type"] == "done"


def test_google_keys_are_not_sent_to_the_laptop(site):
    client = site()()
    client.cookies.set("finsafe_access", "비밀".encode().hex(), domain="finsafe.example.app")
    client.get("/demo")
    client.get("/api/chat")
    sent = [dict(scope["headers"]) for scope in site.seen]
    assert sent and all(b"finsafe_access" not in h.get(b"cookie", b"") and b"authorization" not in h for h in sent)


def test_two_browsers_do_not_see_each_other(site):
    models = lambda: (FakeLLM([{"kind": "그 밖", "product_number": None}]), FakeLLM([]), FakeLLM([]), FakeLLM([{"sentences": []}]))  # noqa: E731
    browser = site(models)
    first, second = browser(), browser()
    first.get("/demo"), second.get("/demo")
    first.post("/api/chat/say", json={"text": "안녕"})
    first.post("/api/chat/new", json={}), second.post("/api/chat/new", json={})
    assert len(first.get("/api/chat").json()["talks"]) == 1 and second.get("/api/chat").json()["talks"] == []


def test_signing_out_goes_back_to_the_site(site):
    client = site()()
    client.get("/demo")
    assert client.post("/api/logout", json={}).status_code == 200
    assert client.get("/chat").json() == {"원래 사이트": "chat"}


def test_the_files_of_the_screen_come_from_the_site(site):
    client = site()()
    client.get("/demo")
    assert client.get("/static/a.js").json() == {"원래 사이트": "static/a.js"}


@pytest.mark.parametrize("broken", [{"on": False}, {"key": "틀린열쇠".encode().hex()}])
def test_when_the_laptop_is_off_it_says_so_and_lets_go(site, broken):
    client = site(**broken)()
    pressed = client.get("/demo", follow_redirects=False)
    assert pressed.status_code == 503 and relay.CLOSED in pressed.text and 'href="/login"' in pressed.text
    assert client.get("/chat").json() == {"원래 사이트": "chat"}


def test_an_answer_that_cannot_be_reached_is_told_in_korean(site):
    client = site(on=False)()
    client.cookies.set(relay.DEMO, "1", domain="finsafe.example.app")
    got = client.post("/api/chat/say", json={"text": "안녕"})
    assert (got.status_code, got.json()) == (503, {"detail": relay.CLOSED})


def test_a_lost_session_starts_again_by_itself(site):
    """시연 서버를 다시 켜면 들어와 있던 것을 잊는다. 연습 계정의 로그인 화면이 나오지 않게 한다."""
    client = site()()
    client.cookies.set(relay.DEMO, "1", domain="finsafe.example.app")
    assert client.get("/login", follow_redirects=False).headers["location"] == "/demo"
    assert client.get("/chat").status_code == 200 and client.get("/api/chat").status_code == 200
    assert client.post("/api/login", json={"login_id": "customer-a", "password": "demo-41035d"}).status_code == 401   # 연습 계정으로는 들어갈 수 없다


def test_the_gate_lets_nobody_in_without_the_key(site):
    guarded = gate.create_gate(KEY, "http://model", site="http://laptop", http=httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200))))
    assert TestClient(guarded).get("/site/demo").status_code == 401
    assert TestClient(gate.create_gate(KEY, "http://model")).get("/site/demo", headers={"Authorization": f"Bearer {KEY}"}).status_code == 404


def test_only_a_site_with_a_laptop_shows_the_button():
    from app.web import create_app
    with_it, without = (TestClient(create_app(make_models=lambda: (FakeLLM([]),) * 4, demo=on)).get("/").text for on in (True, False))
    assert re.search(r'href="/demo">시연</a>\s*<a class="line" href="/login">로그인</a>', with_it) and "/demo" not in without
