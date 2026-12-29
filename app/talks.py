"""한 사람의 상담 보관함. 서버는 요청마다 여기서 꺼내 이어 가고 다시 넣는다. 요청 사이에 아무것도 기억하지 않아도 된다."""
import json
import os
import re
import threading
from contextlib import suppress
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, ValidationError

from app.chat import TalkState
from app.supabase import Conflict, SignedOut, Supabase, Unreachable
from core.decision_log import DEFAULT_LOG_DIR

_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
BUSY_FOR = timedelta(minutes=5)   # 답을 만들다 서버가 멈춰도 이만큼 지나면 다시 말할 수 있다


class Kept(BaseModel):
    state: TalkState
    busy: bool = False            # 지금 답을 만들고 있다
    pending: str | None = None    # 그 답을 기다리는 고객의 말


class Turn(BaseModel):
    """답을 만들 차례. 시작할 때 저장돼 있던 상담과, 아직 내 차례인지 알아보는 표(끝나는 때)."""
    state: TalkState
    until: datetime


class Unreadable(Exception):
    """상담은 있는데 읽을 수 없다. 쓰다가 끊겼거나, 서비스를 고쳐 모양이 바뀌었다."""


class Head(BaseModel):
    chat_id: str
    created_at: str
    title: str


class Talks(Protocol):
    def get(self, chat_id: str) -> Kept | None:
        """없으면 None, 있는데 읽지 못하면 Unreadable."""
    def past(self, besides: str | None = None) -> list[Head]:
        """고객이 한마디라도 한 상담. 최근 것이 먼저다."""
    def take_turn(self, state: TalkState, pending: str | None = None) -> Turn | None:
        """답을 만들 차례를 잡고, 지금 저장돼 있는 상담을 돌려준다. 처음이면 state를 넣는다. 이미 만들고 있거나 남의 상담이면 None."""
    def save(self, state: TalkState, turn: Turn) -> bool:
        """넣고 차례를 돌려준다. 너무 오래 걸려 차례가 다른 말로 넘어갔거나 상담이 지워졌으면 넣지 않고 False."""
    def delete(self, chat_id: str) -> bool:
        """지운다. 답을 만드는 중이어도 지우고, 그 답은 save가 넣지 않는다. 없거나 남의 상담이면 False."""


def _now() -> datetime:
    return datetime.now().astimezone()


class _Record(TalkState):
    customer_id: str
    visitor: str = ""   # 상담한 브라우저의 표. 옛 기록에는 없다
    busy_until: datetime | None = None
    pending: str | None = None


class FileTalks:
    """이 컴퓨터의 파일에 둔다. 계정 네 개를 여럿이 함께 쓰므로 계정과 브라우저의 표가 모두 같아야 보인다."""
    _lock = threading.RLock()   # 쓰는 도중에 읽지 않게 한다

    def __init__(self, customer_id: str, visitor: str):
        self.owner = (customer_id, visitor)

    def get(self, chat_id: str) -> Kept | None:
        record = self._mine(chat_id)
        busy = record is not None and self._busy(record)
        return record and Kept(state=self._state(record), busy=busy, pending=record.pending if busy else None)

    def past(self, besides: str | None = None) -> list[Head]:
        records = []
        for path in self._folder().glob("*.json"):
            with suppress(Unreadable):   # 하나 때문에 다른 상담까지 못 보게 하지 않는다
                records.append(self._mine(path.stem))
        heads = [Head(chat_id=r.chat_id, created_at=r.created_at, title=r.title) for r in records if r and r.title and r.chat_id != besides]
        return sorted(heads, key=lambda head: head.created_at, reverse=True)

    def take_turn(self, state: TalkState, pending: str | None = None) -> Turn | None:
        with self._lock:
            path, record = self._path(state.chat_id), self._mine(state.chat_id)
            if path is None or path.exists() and (record is None or self._busy(record)):
                return None
            turn = Turn(state=self._state(record) if record else state, until=_now() + BUSY_FOR)
            self._write(turn.state, turn.until, pending)
            return turn

    def save(self, state: TalkState, turn: Turn) -> bool:
        with self._lock:
            record = self._mine(state.chat_id)
            if record is None or record.busy_until != turn.until:
                return False
            self._write(state)
        if state.log:
            state.log.save()
        return True

    def delete(self, chat_id: str) -> bool:
        with self._lock:
            mine = self._mine(chat_id) is not None
            if mine:
                self._path(chat_id).unlink()
        return mine

    # ---- 안에서 쓰는 것 ----

    @staticmethod
    def _folder() -> Path:
        return Path(os.environ.get("DECISION_LOG_DIR", DEFAULT_LOG_DIR)) / "chats"

    def _path(self, chat_id: str) -> Path | None:
        return self._folder() / f"{chat_id}.json" if re.fullmatch(r"[0-9A-Za-z-]+", chat_id) and self.owner[1] else None

    def _mine(self, chat_id: str) -> _Record | None:
        path = self._path(chat_id)
        try:
            with self._lock:
                record = _Record.model_validate_json(path.read_text(encoding="utf-8")) if path and path.exists() else None
        except (ValidationError, UnicodeDecodeError):   # 뒤의 것은 글자의 가운데에서 끊긴 파일이다
            raise Unreadable from None
        return record if record and (record.customer_id, record.visitor) == self.owner else None

    @staticmethod
    def _busy(record: _Record) -> bool:
        return record.busy_until is not None and record.busy_until > _now()

    @staticmethod
    def _state(record: _Record) -> TalkState:
        return TalkState(**{name: getattr(record, name) for name in TalkState.model_fields})

    def _write(self, state: TalkState, busy_until: datetime | None = None, pending: str | None = None) -> None:
        path = self._path(state.chat_id)
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        record = _Record(**{name: getattr(state, name) for name in TalkState.model_fields}, customer_id=self.owner[0], visitor=self.owner[1], busy_until=busy_until, pending=pending)
        path.write_text(json.dumps(record.model_dump(mode="json"), ensure_ascii=False, indent=2), encoding="utf-8")


class SupabaseTalks:
    """회원의 상담을 Supabase에 둔다. 누구의 것인지는 토큰을 보고 데이터베이스가 가린다."""

    def __init__(self, base: Supabase, access: str):
        self.base, self.access = base, access

    def get(self, chat_id: str) -> Kept | None:
        if not _UUID.fullmatch(chat_id):
            return None
        rows = self.base.read(self.access, "talks", select="state,busy_until,pending", chat_id=f"eq.{chat_id}")
        if not rows:
            return None
        until = rows[0]["busy_until"]
        busy = until is not None and datetime.fromisoformat(until) > _now()
        return Kept(state=self._state(rows[0]), busy=busy, pending=rows[0]["pending"] if busy else None)

    def past(self, besides: str | None = None) -> list[Head]:
        others = {"chat_id": f"neq.{besides}"} if besides and _UUID.fullmatch(besides) else {}
        return [Head(**row) for row in self.base.read(self.access, "talks", select="chat_id,created_at,title", title="not.is.null", order="created_at.desc", limit="50", **others)]

    def take_turn(self, state: TalkState, pending: str | None = None) -> Turn | None:
        now = _now().astimezone(timezone.utc)
        until = now + BUSY_FOR
        mark, free = {"busy_until": until.isoformat(), "pending": pending}, f'(busy_until.is.null,busy_until.lt."{now.isoformat()}")'
        try:
            taken = self.base.change(self.access, "talks", mark, select="state", chat_id=f"eq.{state.chat_id}", **{"or": free})
            if not taken:   # 처음 말하는 상담이라 줄이 없거나, 이미 답을 만들고 있다
                self.base.insert(self.access, "talks", {**self._row(state), **mark})
            return Turn(state=self._state(taken[0]) if taken else state, until=until)
        except Conflict:
            return None
        except Unreachable:   # 차례는 잡혔는데 그 대답만 끊겼을 수 있다. 아무도 답을 만들지 않는데 5분을 기다리지 않게 돌려준다
            with suppress(Unreachable, SignedOut):
                self._if_mine(state.chat_id, until, {"busy_until": None, "pending": None})
            raise

    def save(self, state: TalkState, turn: Turn) -> bool:
        return self._if_mine(state.chat_id, turn.until, self._row(state))

    def delete(self, chat_id: str) -> bool:
        return bool(_UUID.fullmatch(chat_id) and self.base.remove(self.access, "talks", select="chat_id", chat_id=f"eq.{chat_id}"))

    def _if_mine(self, chat_id: str, until: datetime, values: dict) -> bool:
        """아직 내 차례일 때만 고친다."""
        return bool(self.base.change(self.access, "talks", values, select="chat_id", chat_id=f"eq.{chat_id}", busy_until=f"eq.{until.isoformat()}"))

    @staticmethod
    def _state(row: dict) -> TalkState:
        try:
            return TalkState.model_validate(row["state"])
        except ValidationError:
            raise Unreadable from None

    @staticmethod
    def _row(state: TalkState) -> dict:
        return {"chat_id": state.chat_id, "created_at": state.created_at, "title": state.title, "state": state.model_dump(mode="json"), "busy_until": None, "pending": None}
