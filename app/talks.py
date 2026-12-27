"""한 사람의 상담 보관함. 서버는 요청마다 여기서 꺼내 이어 가고 다시 넣는다. 요청 사이에 아무것도 기억하지 않아도 된다."""
import json
import os
import re
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, ValidationError

from app.chat import TalkState
from app.decision_log import DEFAULT_LOG_DIR
from app.supabase import Conflict, Supabase

_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
BUSY_FOR = timedelta(minutes=5)   # 답을 만들다 서버가 멈춰도 이만큼 지나면 다시 말할 수 있다


class Kept(BaseModel):
    state: TalkState
    busy: bool = False            # 지금 답을 만들고 있다
    pending: str | None = None    # 그 답을 기다리는 고객의 말


class Head(BaseModel):
    chat_id: str
    created_at: str
    title: str


class Talks(Protocol):
    def get(self, chat_id: str) -> Kept | None: ...
    def past(self, besides: str | None = None) -> list[Head]:
        """고객이 한마디라도 한 상담. 최근 것이 먼저다."""
    def take_turn(self, state: TalkState, pending: str | None = None) -> TalkState | None:
        """답을 만들 차례를 잡고, 지금 저장돼 있는 상담을 돌려준다. 처음이면 state를 넣는다. 이미 만들고 있거나 남의 상담이면 None."""
    def save(self, state: TalkState) -> None:
        """넣고 차례를 돌려준다."""


def _now() -> datetime:
    return datetime.now().astimezone()


class _Record(TalkState):
    customer_id: str
    visitor: str = ""   # 상담한 브라우저의 표. 옛 기록에는 없다
    busy_until: datetime | None = None
    pending: str | None = None


class FileTalks:
    """이 컴퓨터의 파일에 둔다. 계정 네 개를 여럿이 함께 쓰므로 계정과 브라우저의 표가 모두 같아야 보인다."""
    _lock = threading.Lock()

    def __init__(self, customer_id: str, visitor: str):
        self.owner = (customer_id, visitor)

    def get(self, chat_id: str) -> Kept | None:
        record = self._mine(chat_id)
        busy = record is not None and self._busy(record)
        return record and Kept(state=self._state(record), busy=busy, pending=record.pending if busy else None)

    def past(self, besides: str | None = None) -> list[Head]:
        records = [self._mine(path.stem) for path in self._folder().glob("*.json")]
        heads = [Head(chat_id=r.chat_id, created_at=r.created_at, title=r.title) for r in records if r and r.title and r.chat_id != besides]
        return sorted(heads, key=lambda head: head.created_at, reverse=True)

    def take_turn(self, state: TalkState, pending: str | None = None) -> TalkState | None:
        with self._lock:
            path, record = self._path(state.chat_id), self._mine(state.chat_id)
            if path is None or path.exists() and (record is None or self._busy(record)):
                return None
            now = self._state(record) if record else state
            self._write(now, _now() + BUSY_FOR, pending)
            return now

    def save(self, state: TalkState) -> None:
        with self._lock:
            self._write(state)
        if state.log:
            state.log.save()

    # ---- 안에서 쓰는 것 ----

    @staticmethod
    def _folder() -> Path:
        return Path(os.environ.get("DECISION_LOG_DIR", DEFAULT_LOG_DIR)) / "chats"

    def _path(self, chat_id: str) -> Path | None:
        return self._folder() / f"{chat_id}.json" if re.fullmatch(r"[0-9A-Za-z-]+", chat_id) and self.owner[1] else None

    def _mine(self, chat_id: str) -> _Record | None:
        path = self._path(chat_id)
        try:
            record = _Record.model_validate_json(path.read_text(encoding="utf-8")) if path and path.exists() else None
        except ValidationError:   # 쓰다가 꺼진 파일 하나 때문에 다른 상담까지 못 보게 하지 않는다
            return None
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
        return Kept(state=TalkState.model_validate(rows[0]["state"]), busy=busy, pending=rows[0]["pending"] if busy else None)

    def past(self, besides: str | None = None) -> list[Head]:
        others = {"chat_id": f"neq.{besides}"} if besides and _UUID.fullmatch(besides) else {}
        return [Head(**row) for row in self.base.read(self.access, "talks", select="chat_id,created_at,title", title="not.is.null", order="created_at.desc", limit="50", **others)]

    def take_turn(self, state: TalkState, pending: str | None = None) -> TalkState | None:
        now = _now().astimezone(timezone.utc)
        turn = {"busy_until": (now + BUSY_FOR).isoformat(), "pending": pending}
        free = f'(busy_until.is.null,busy_until.lt."{now.isoformat()}")'
        taken = self.base.change(self.access, "talks", turn, select="state", chat_id=f"eq.{state.chat_id}", **{"or": free})
        if taken:
            return TalkState.model_validate(taken[0]["state"])
        try:   # 처음 말하는 상담이라 줄이 없거나, 이미 답을 만들고 있다
            self.base.insert(self.access, "talks", {**self._row(state), **turn})
        except Conflict:
            return None
        return state

    def save(self, state: TalkState) -> None:
        if not self.base.change(self.access, "talks", self._row(state), select="chat_id", chat_id=f"eq.{state.chat_id}"):
            self.base.insert(self.access, "talks", self._row(state))

    @staticmethod
    def _row(state: TalkState) -> dict:
        return {"chat_id": state.chat_id, "created_at": state.created_at, "title": state.title, "state": state.model_dump(mode="json"), "busy_until": None, "pending": None}
