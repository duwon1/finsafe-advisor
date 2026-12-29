"""상담을 꺼내고 넣는 보관함(app/talks.py)의 파일 판. 데이터베이스 판은 test_supabase.py에 있다."""
import json
from datetime import datetime, timedelta

import pytest

from app import talks as t
from app.chat import Message, TalkState
from core.decision_log import DecisionLog


@pytest.fixture
def box(tmp_path, monkeypatch):
    monkeypatch.setenv("DECISION_LOG_DIR", str(tmp_path))
    return lambda customer="C-A", visitor="v1": t.FileTalks(customer, visitor)


def talk(chat_id="1", *words, at="2026-12-01T09:00:00+09:00", **more):
    return TalkState(chat_id=chat_id, created_at=at, messages=[Message(role="AI", text="안녕하세요"), *(Message(role="고객", text=w) for w in words)], **more)


def keep(box, state):
    """상담을 넣어 둔다. 진짜 서버처럼 차례를 잡은 뒤에만 넣는다."""
    assert box.save(state, box.take_turn(state))


def test_what_was_saved_comes_back(box):
    state = talk("1", "안녕", to_ask=["세금은요?"], steps={1: [{"title": "투자성향"}]})
    keep(box(), state)
    assert box().get("1") == t.Kept(state=state, busy=False)


def test_a_talk_belongs_to_one_person_in_one_browser(box):
    keep(box(), talk("1", "안녕"))
    for other in (box("C-B"), box(visitor="v2")):
        assert other.get("1") is None and other.past() == [] and not other.take_turn(talk("1", "덮어쓰기"))
    assert box().get("1").state.title == "안녕"


def test_without_a_browser_mark_nothing_is_kept_or_shown(box):
    """누구의 것인지 적히지 않은 옛 기록이다."""
    assert box(visitor="").take_turn(talk("1", "안녕")) is None
    assert box(visitor="").get("1") is None and box(visitor="").past() == []


def test_past_talks_are_the_ones_with_words_latest_first(box):
    keep(box(), talk("1", "먼저", at="2026-12-01T09:00:00+09:00"))
    keep(box(), talk("2", "나중", at="2026-12-02T09:00:00+09:00"))
    keep(box(), talk("3"))   # 인사만 하고 끝난 상담
    assert [(h.chat_id, h.title) for h in box().past()] == [("2", "나중"), ("1", "먼저")]
    assert [h.chat_id for h in box().past(besides="2")] == ["1"]


def test_only_one_answer_is_made_at_a_time(box):
    state = talk("1", "안녕")
    turn = box().take_turn(state, "두 번째 말")
    assert turn.state == state
    assert box().take_turn(state) is None
    assert box().get("1") == t.Kept(state=state, busy=True, pending="두 번째 말")   # 새로 고쳐도 방금 한 말이 보이게 한다
    assert box().save(state, turn)
    assert box().get("1") == t.Kept(state=state) and box().take_turn(state)


def test_the_turn_starts_from_what_is_saved_now(box):
    """읽은 뒤 차례를 잡기까지 다른 탭이 답을 받았으면, 옛 상담으로 그 답을 덮어쓰지 않는다."""
    old, new = talk("1", "안녕"), talk("1", "안녕", "다른 탭의 말")
    keep(box(), new)
    assert box().take_turn(old).state == new and box().get("1").state == new


def test_an_answer_that_comes_after_its_turn_is_thrown_away(box, monkeypatch):
    """답이 5분을 넘겨 다음 말이 시작됐으면, 늦게 온 첫 답이 새 답을 지우거나 새 차례를 풀지 않는다."""
    start, answered = talk("1", "안녕"), talk("1", "안녕", "두 번째 말")
    first = box().take_turn(start, "안녕")
    later = datetime.now().astimezone() + t.BUSY_FOR + timedelta(seconds=1)
    monkeypatch.setattr(t, "_now", lambda: later)
    second = box().take_turn(start, "두 번째 말")
    assert not box().save(talk("1", "늦은 답"), first) and box().get("1") == t.Kept(state=start, busy=True, pending="두 번째 말")
    assert box().save(answered, second)
    assert not box().save(start, first) and box().get("1").state == answered


def test_a_turn_that_was_never_given_back_ends_by_itself(box, monkeypatch):
    box().take_turn(talk("1", "안녕"), "답을 못 받은 말")
    later = datetime.now().astimezone() + t.BUSY_FOR + timedelta(seconds=1)
    monkeypatch.setattr(t, "_now", lambda: later)
    assert box().get("1") == t.Kept(state=talk("1", "안녕")) and box().take_turn(talk("1", "안녕"))   # 답하지 못한 말도 더는 보이지 않는다


def test_a_deleted_talk_is_gone_and_only_its_owner_can_delete_it(box):
    keep(box(), talk("1", "안녕"))
    keep(box(), talk("2", "남길 말"))
    assert not box("C-B").delete("1") and not box(visitor="v2").delete("1") and not box().delete("없음") and box().get("1")
    assert box().delete("1") and box().get("1") is None and not box().delete("1")
    assert [h.chat_id for h in box().past()] == ["2"]


def test_an_answer_does_not_bring_a_deleted_talk_back(box):
    turn = box().take_turn(talk("1", "안녕"), "두 번째 말")
    assert box().delete("1")
    assert not box().save(talk("1", "안녕", "두 번째 말"), turn) and box().get("1") is None and box().past() == []


def test_the_decision_log_is_written_next_to_the_talk(box, tmp_path):
    log = DecisionLog(customer_id="C-A", question="q")
    keep(box(), talk("1", "안녕", log=log))
    keep(box(), talk("1", "안녕", log=log))
    [saved] = tmp_path.glob("*.json")
    assert json.loads(saved.read_text(encoding="utf-8"))["consultation_id"] == log.consultation_id


def test_a_broken_file_does_not_hide_the_others(box, tmp_path):
    keep(box(), talk("1", "안녕"))
    (tmp_path / "chats" / "broken.json").write_text("", encoding="utf-8")
    assert [h.chat_id for h in box().past()] == ["1"]
    with pytest.raises(t.Unreadable):   # 없는 상담과 다르다. 새 상담을 열어야 한다
        box().get("broken")


@pytest.mark.parametrize("chat_id", ["../x", "..\\x", "a/b", "", "C:x"])
def test_a_strange_number_is_not_a_file_name(box, chat_id):
    assert box().get(chat_id) is None


def test_a_file_cut_in_the_middle_of_a_letter_does_not_hide_the_others(box, tmp_path):
    keep(box(), talk("1", "안녕"))
    keep(box(), talk("2", "또 안녕"))
    file = tmp_path / "chats" / "2.json"
    file.write_bytes(file.read_bytes().split("안녕".encode())[0] + "안".encode()[:2])
    with pytest.raises(t.Unreadable):
        box().get("2")
    assert [head.chat_id for head in box().past()] == ["1"]


def test_old_records_can_still_be_read(box, tmp_path):
    (tmp_path / "chats").mkdir()
    old = {"chat_id": "old1", "customer_id": "C-A", "visitor": "v1", "created_at": "2026-12-25T09:00:00+09:00",
           "messages": [{"role": "AI", "text": "안녕하세요"}, {"role": "고객", "text": "퇴직금이요"}]}
    (tmp_path / "chats" / "old1.json").write_text(json.dumps(old), encoding="utf-8")
    assert box().get("old1").state.title == "퇴직금이요"
