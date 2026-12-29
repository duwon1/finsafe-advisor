"""Supabase와 이야기하기(app/supabase.py)와 거기에 두는 상담(app/talks.py의 SupabaseTalks)."""
import json
from datetime import datetime, timedelta

import httpx
import pytest

pytest.importorskip("httpx")

from app import talks as t  # noqa: E402
from app.chat import Message, TalkState  # noqa: E402
from app.supabase import Conflict, SignedOut, Supabase, Unreachable, claims  # noqa: E402
from app.door import google_address  # noqa: E402
from fake_supabase import CLIENT, KEY, URL, FakeSupabase  # noqa: E402

BACK = "http://localhost:7860/auth/callback"
NONCE = "n" * 43
ONE, TWO = "11111111-1111-4111-8111-111111111111", "22222222-2222-4222-8222-222222222222"


@pytest.fixture
def fake():
    return FakeSupabase()


@pytest.fixture
def base(fake):
    return Supabase(URL + "/", KEY, fake.http)   # 주소 끝의 빗금은 있어도 된다


def sign_in(fake, base, name="김회원"):
    return base.sign_in(id_token(fake, name), NONCE)


def id_token(fake, name="김회원", client=CLIENT):
    return fake.google(google_address(client, NONCE, BACK), name).split("#id_token=")[1].split("&")[0]


def talk(chat_id=ONE, *words, at="2026-12-01T09:00:00+09:00", **more):
    return TalkState(chat_id=chat_id, created_at=at, messages=[Message(role="AI", text="안녕하세요"), *(Message(role="고객", text=w) for w in words)], **more)


def keep(box, state):
    """상담을 넣어 둔다. 진짜 서버처럼 차례를 잡은 뒤에만 넣는다."""
    assert box.save(state, box.take_turn(state))


# ---- 로그인 ----

def test_googles_word_is_taken_only_for_our_app_and_the_browser_that_asked(fake, base):
    token = id_token(fake)
    for stolen, nonce in ((token, "m" * 43), (id_token(fake, client="2-other.apps.googleusercontent.com"), NONCE), ("a.b.c", NONCE)):
        with pytest.raises(SignedOut):
            base.sign_in(stolen, nonce)
    assert claims(base.sign_in(token, NONCE).access)["user_metadata"]["name"] == "김회원"
    sent = fake.requests[-1]
    assert (sent.method, sent.url.path, dict(sent.url.params), sent.headers["apikey"]) == ("POST", "/auth/v1/token", {"grant_type": "id_token"}, KEY)
    assert json.loads(sent.content) == {"provider": "google", "id_token": token, "nonce": NONCE}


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


def test_a_busy_login_server_is_not_a_reason_to_sign_out():
    """로그인 서버는 새 열쇠를 달라는 요청이 한꺼번에 몰리면 409를 준다."""
    with pytest.raises(Unreachable):
        answering(409).refresh("token")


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
    keep(box, talk(ONE, "안녕")); box.get(ONE); box.past()
    assert len(fake.requests) > before and all(r.headers["authorization"] == f"Bearer {tokens.access}" for r in fake.requests[before:])


def test_what_was_saved_comes_back(fake, base):
    box, state = t.SupabaseTalks(base, sign_in(fake, base).access), talk(ONE, "퇴직금이요", to_ask=["세금은요?"], steps={1: [{"title": "투자성향"}]})
    keep(box, state)
    assert box.get(ONE) == t.Kept(state=state, busy=False) and box.get(TWO) is None
    [row] = fake.tables["talks"]
    assert (row["title"], row["busy_until"], row["created_at"]) == ("퇴직금이요", None, state.created_at)


def test_a_talk_of_another_member_is_out_of_reach(fake, base):
    mine, other = (t.SupabaseTalks(base, sign_in(fake, base, name).access) for name in ("가", "나"))
    keep(mine, talk(ONE, "내 말"))
    assert other.get(ONE) is None and other.past() == [] and other.take_turn(talk(ONE, "덮어쓰기")) is None
    turn = mine.take_turn(talk(ONE))
    assert not other.save(talk(ONE, "덮어쓰기"), turn) and mine.save(turn.state, turn)
    assert mine.get(ONE).state.title == "내 말"


def test_only_one_answer_is_made_at_a_time(fake, base, monkeypatch):
    box, state = t.SupabaseTalks(base, sign_in(fake, base).access), talk(ONE, "안녕")
    turn = box.take_turn(state, "두 번째 말")
    assert turn.state == state and box.take_turn(state) is None
    assert box.get(ONE) == t.Kept(state=state, busy=True, pending="두 번째 말")
    assert box.save(state, turn)
    assert box.get(ONE) == t.Kept(state=state) and box.take_turn(state, "세 번째 말")
    later = datetime.now().astimezone() + t.BUSY_FOR + timedelta(seconds=1)
    monkeypatch.setattr(t, "_now", lambda: later)
    assert box.get(ONE) == t.Kept(state=state) and box.take_turn(state)


def test_the_turn_starts_from_what_is_saved_now(fake, base):
    """읽은 뒤 차례를 잡기까지 다른 탭이 답을 받았으면, 옛 상담으로 그 답을 덮어쓰지 않는다."""
    box, old, new = t.SupabaseTalks(base, sign_in(fake, base).access), talk(ONE, "안녕"), talk(ONE, "안녕", "다른 탭의 말")
    keep(box, new)
    assert box.take_turn(old).state == new and box.get(ONE).state == new


def test_an_answer_that_comes_after_its_turn_is_thrown_away(fake, base, monkeypatch):
    """답이 5분을 넘겨 다음 말이 시작됐으면, 늦게 온 첫 답이 새 답을 지우거나 새 차례를 풀지 않는다."""
    box, start, answered = t.SupabaseTalks(base, sign_in(fake, base).access), talk(ONE, "안녕"), talk(ONE, "안녕", "두 번째 말")
    first = box.take_turn(start, "안녕")
    later = datetime.now().astimezone() + t.BUSY_FOR + timedelta(seconds=1)
    monkeypatch.setattr(t, "_now", lambda: later)
    second = box.take_turn(start, "두 번째 말")
    assert not box.save(talk(ONE, "늦은 답"), first) and box.get(ONE) == t.Kept(state=start, busy=True, pending="두 번째 말")
    assert box.save(answered, second)
    assert not box.save(start, first) and box.get(ONE).state == answered


@pytest.mark.parametrize("started", [True, False])
def test_a_turn_whose_reply_was_lost_is_given_back(fake, base, started):
    """차례는 잡혔는데 그 대답만 끊기면, 아무도 답을 만들지 않는데 5분을 기다리게 된다."""
    box = t.SupabaseTalks(base, sign_in(fake, base).access)
    if started:
        keep(box, talk(ONE, "안녕"))
    fake.lose = 1 if started else 2   # 처음 말하는 상담이면 고치기 다음의 넣기에서 끊긴다
    with pytest.raises(Unreachable):
        box.take_turn(talk(ONE, "안녕"), "두 번째 말")
    assert fake.tables["talks"][0]["busy_until"] is None and box.take_turn(talk(ONE, "안녕"))


def test_a_talk_that_cannot_be_read_is_not_a_missing_one(fake, base):
    """서비스를 고쳐 상담의 모양이 바뀌었을 때다. 새 상담을 열어야 한다."""
    box = t.SupabaseTalks(base, sign_in(fake, base).access)
    keep(box, talk(ONE, "안녕"))
    fake.tables["talks"][0]["state"] = {"옛": "모양"}
    with pytest.raises(t.Unreadable):
        box.get(ONE)


def test_past_talks_are_the_ones_with_words_latest_first(fake, base):
    box = t.SupabaseTalks(base, sign_in(fake, base).access)
    for chat_id, words, day in ((ONE, ["먼저"], 1), (TWO, ["나중"], 2), ("33333333-3333-4333-8333-333333333333", [], 3)):
        keep(box, talk(chat_id, *words, at=f"2026-12-0{day}T09:00:00+09:00"))
    assert [(h.chat_id, h.title) for h in box.past()] == [(TWO, "나중"), (ONE, "먼저")] and [h.chat_id for h in box.past(besides=TWO)] == [ONE]


def test_a_deleted_talk_is_gone_and_only_its_owner_can_delete_it(fake, base):
    mine, other = (t.SupabaseTalks(base, sign_in(fake, base, name).access) for name in ("가", "나"))
    keep(mine, talk(ONE, "안녕"))
    keep(mine, talk(TWO, "남길 말"))
    assert not other.delete(ONE) and mine.get(ONE)
    fake.tables["talks"][0]["state"] = {"옛": "모양"}   # 목록에는 보이므로 읽지 못해도 지울 수 있어야 한다
    assert mine.delete(ONE) and mine.get(ONE) is None and not mine.delete(ONE)
    assert [h.chat_id for h in mine.past()] == [TWO]


def test_an_answer_does_not_bring_a_deleted_talk_back(fake, base):
    box = t.SupabaseTalks(base, sign_in(fake, base).access)
    turn = box.take_turn(talk(ONE, "안녕"), "두 번째 말")
    assert box.delete(ONE)
    assert not box.save(talk(ONE, "안녕", "두 번째 말"), turn) and fake.tables["talks"] == []


@pytest.mark.parametrize("chat_id", ["../x", "1", "", ONE + "&select=*"])
def test_a_strange_number_is_never_sent(fake, base, chat_id):
    box = t.SupabaseTalks(base, sign_in(fake, base).access)
    before = len(fake.requests)
    assert box.get(chat_id) is None and not box.delete(chat_id) and len(fake.requests) == before


def test_a_letter_the_database_cannot_keep_is_left_out(fake, base):
    """PostgreSQL의 jsonb는 NUL 글자를 받지 않는다. 고객이 넣으면 상담이 저장되지 않는다."""
    box = t.SupabaseTalks(base, sign_in(fake, base).access)
    keep(box, talk(ONE, "안\x00녕", r"글자 그대로 \u0000"))
    assert [m.text for m in box.get(ONE).state.messages[1:]] == ["안녕", r"글자 그대로 \u0000"] and fake.tables["talks"][0]["title"] == "안녕"
