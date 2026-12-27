"""Supabase와 이야기하기(app/supabase.py)와 거기에 두는 상담(app/talks.py의 SupabaseTalks)."""
import json
from datetime import datetime, timedelta
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest

pytest.importorskip("httpx")

from app import talks as t  # noqa: E402
from app.chat import Message, TalkState  # noqa: E402
from app.supabase import Conflict, SignedOut, Supabase, Unreachable, challenge_of, claims  # noqa: E402
from fake_supabase import KEY, URL, FakeSupabase  # noqa: E402

BACK = "http://localhost:7860/auth/callback"
VERIFIER = "v" * 43
ONE, TWO = "11111111-1111-4111-8111-111111111111", "22222222-2222-4222-8222-222222222222"


@pytest.fixture
def fake():
    return FakeSupabase()


@pytest.fixture
def base(fake):
    return Supabase(URL + "/", KEY, fake.http)   # 주소 끝의 빗금은 있어도 된다


def sign_in(fake, base, name="김회원"):
    back = fake.google(base.authorize_url(challenge_of(VERIFIER), BACK), name)
    return base.exchange(parse_qs(urlsplit(back).query)["code"][0], VERIFIER)


def talk(chat_id=ONE, *words, at="2026-12-01T09:00:00+09:00", **more):
    return TalkState(chat_id=chat_id, created_at=at, messages=[Message(role="AI", text="안녕하세요"), *(Message(role="고객", text=w) for w in words)], **more)


# ---- 로그인 ----

def test_the_login_address(base):
    url = urlsplit(base.authorize_url(challenge_of(VERIFIER), BACK))
    assert f"{url.scheme}://{url.netloc}{url.path}" == f"{URL}/auth/v1/authorize"
    assert parse_qs(url.query) == {"provider": ["google"], "redirect_to": [BACK], "code_challenge": [challenge_of(VERIFIER)], "code_challenge_method": ["s256"]}


def test_the_challenge_is_the_one_in_the_standard():
    """RFC 7636 부록 B의 예."""
    assert challenge_of("dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk") == "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM"


def test_a_code_works_once_and_only_with_its_own_verifier(fake, base):
    back = fake.google(base.authorize_url(challenge_of(VERIFIER), BACK))
    code = parse_qs(urlsplit(back).query)["code"][0]
    with pytest.raises(SignedOut):
        base.exchange(code, "w" * 43)   # 남이 만든 로그인 주소를 누른 것과 같다
    tokens = sign_in(fake, base)
    assert claims(tokens.access)["user_metadata"]["name"] == "김회원"
    sent = fake.requests[-1]
    assert (sent.method, sent.url.path, dict(sent.url.params)) == ("POST", "/auth/v1/token", {"grant_type": "pkce"})
    assert set(json.loads(sent.content)) == {"auth_code", "code_verifier"} and sent.headers["apikey"] == KEY


def test_a_refresh_token_is_exchanged_for_new_ones(fake, base):
    old = sign_in(fake, base)
    fake.reuse = 0   # 진짜는 10초 안에 한 번 더 온 것까지 받아 준다. 한 화면이 요청 둘을 함께 보낼 때가 있다
    new = base.refresh(old.refresh)
    assert new.access != old.access and new.refresh != old.refresh
    with pytest.raises(SignedOut):
        base.refresh(old.refresh)


@pytest.mark.parametrize("token", ["", "abc", "a.b.c", "a.e30.c"])
def test_a_token_that_is_not_one_has_no_claims(token):
    assert claims(token).get("sub") is None


# ---- 오류를 가르기: 로그아웃된 것과 잠깐 안 되는 것은 다르다 ----

def answering(status, body=None):
    return Supabase(URL, KEY, httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(status, json=body or {}))))


@pytest.mark.parametrize("status, error", [(401, SignedOut), (409, Conflict), (500, Unreachable), (503, Unreachable), (540, Unreachable), (429, Unreachable), (404, Unreachable), (403, Unreachable)])
def test_each_failure_has_its_own_name(status, error):
    with pytest.raises(error):
        answering(status).read("token", "talks", select="state")


def test_not_reaching_the_server_is_not_being_signed_out(fake, base):
    tokens = sign_in(fake, base)
    fake.down = True
    for ask in (lambda: base.refresh(tokens.refresh), lambda: base.read(tokens.access, "talks", select="state")):
        with pytest.raises(Unreachable):
            ask()


# ---- 상담 ----

def test_every_request_carries_the_members_own_token(fake, base):
    """관리자 열쇠를 쓰지 않는다. 회원의 토큰이라야 "내 줄만" 규칙이 걸린다."""
    tokens = sign_in(fake, base)
    before, box = len(fake.requests), t.SupabaseTalks(base, tokens.access)
    box.take_turn(talk(ONE, "안녕")); box.save(talk(ONE, "안녕")); box.get(ONE); box.past()
    assert len(fake.requests) > before and all(r.headers["authorization"] == f"Bearer {tokens.access}" for r in fake.requests[before:])


def test_what_was_saved_comes_back(fake, base):
    box, state = t.SupabaseTalks(base, sign_in(fake, base).access), talk(ONE, "퇴직금이요", to_ask=["세금은요?"], steps={1: [{"title": "투자성향"}]})
    box.save(state)
    assert box.get(ONE) == t.Kept(state=state, busy=False) and box.get(TWO) is None
    [row] = fake.tables["talks"]
    assert (row["title"], row["busy_until"], row["created_at"]) == ("퇴직금이요", None, state.created_at)


def test_a_talk_of_another_member_is_out_of_reach(fake, base):
    mine, other = (t.SupabaseTalks(base, sign_in(fake, base, name).access) for name in ("가", "나"))
    mine.save(talk(ONE, "내 말"))
    assert other.get(ONE) is None and other.past() == [] and not other.take_turn(talk(ONE, "덮어쓰기"))
    with pytest.raises(Conflict):
        other.save(talk(ONE, "덮어쓰기"))
    assert mine.get(ONE).state.title == "내 말"


def test_only_one_answer_is_made_at_a_time(fake, base, monkeypatch):
    box, state = t.SupabaseTalks(base, sign_in(fake, base).access), talk(ONE, "안녕")
    assert box.take_turn(state, "두 번째 말") == state and box.take_turn(state) is None
    assert box.get(ONE) == t.Kept(state=state, busy=True, pending="두 번째 말")
    box.save(state)
    assert box.get(ONE) == t.Kept(state=state) and box.take_turn(state, "세 번째 말")
    later = datetime.now().astimezone() + t.BUSY_FOR + timedelta(seconds=1)
    monkeypatch.setattr(t, "_now", lambda: later)
    assert box.get(ONE) == t.Kept(state=state) and box.take_turn(state)


def test_the_turn_starts_from_what_is_saved_now(fake, base):
    """읽은 뒤 차례를 잡기까지 다른 탭이 답을 받았으면, 옛 상담으로 그 답을 덮어쓰지 않는다."""
    box, old, new = t.SupabaseTalks(base, sign_in(fake, base).access), talk(ONE, "안녕"), talk(ONE, "안녕", "다른 탭의 말")
    box.save(new)
    assert box.take_turn(old) == new and box.get(ONE).state == new


def test_past_talks_are_the_ones_with_words_latest_first(fake, base):
    box = t.SupabaseTalks(base, sign_in(fake, base).access)
    for chat_id, words, day in ((ONE, ["먼저"], 1), (TWO, ["나중"], 2), ("33333333-3333-4333-8333-333333333333", [], 3)):
        box.save(talk(chat_id, *words, at=f"2026-12-0{day}T09:00:00+09:00"))
    assert [(h.chat_id, h.title) for h in box.past()] == [(TWO, "나중"), (ONE, "먼저")] and [h.chat_id for h in box.past(besides=TWO)] == [ONE]


@pytest.mark.parametrize("chat_id", ["../x", "1", "", ONE + "&select=*"])
def test_a_strange_number_is_never_sent(fake, base, chat_id):
    box = t.SupabaseTalks(base, sign_in(fake, base).access)
    before = len(fake.requests)
    assert box.get(chat_id) is None and len(fake.requests) == before


def test_a_letter_the_database_cannot_keep_is_left_out(fake, base):
    """PostgreSQL의 jsonb는 NUL 글자를 받지 않는다. 고객이 넣으면 상담이 저장되지 않는다."""
    box = t.SupabaseTalks(base, sign_in(fake, base).access)
    box.save(talk(ONE, "안\x00녕", r"글자 그대로 \u0000"))
    assert [m.text for m in box.get(ONE).state.messages[1:]] == ["안녕", r"글자 그대로 \u0000"] and fake.tables["talks"][0]["title"] == "안녕"
