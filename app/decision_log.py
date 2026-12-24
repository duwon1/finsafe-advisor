"""단계별 판단 근거를 JSON 파일로 남기는 판단 기록."""

import json
import os
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field, PrivateAttr

STEP_RISK = "위험 성향 확인"
STEP_EXTRACT = "조건 추출"
STEP_SUITABILITY = "적합성 검사"
STEP_RETRIEVE = "후보 검색"
STEP_RECOMMEND = "추천 선택"
STEP_NEEDS = "꼭 원하는 것"
STEP_SELF_CHECK = "스스로 검사"
STEP_FACT = "사실 검증"
STEP_CAUTION = "주의 문장"
STEP_APPROVAL = "고객 승인"

DEFAULT_LOG_DIR = "logs/decisions"


class LogEntry(BaseModel):
    step: str
    result: str
    basis: str | None = None
    detail: dict = Field(default_factory=dict)


class DecisionLog(BaseModel):
    consultation_id: str = Field(default_factory=lambda: uuid4().hex)
    created_at: str = Field(default_factory=lambda: datetime.now().astimezone().isoformat())
    customer_id: str
    question: str
    entries: list[LogEntry] = Field(default_factory=list)
    approval: Literal["대기", "승인", "거절"] | None = None
    _on_step: Callable[[LogEntry], None] | None = PrivateAttr(default=None)   # 화면이 단계가 끝날 때마다 그리게 한다

    def add(self, step: str, result: str, basis: str | None = None, detail: dict | None = None) -> None:
        entry = LogEntry(step=step, result=result, basis=basis, detail=detail or {})
        self.entries.append(entry)
        if self._on_step:
            self._on_step(entry)

    def record_approval(self, approved: bool) -> None:
        self.approval = "승인" if approved else "거절"
        self.add(STEP_APPROVAL, self.approval)

    def save(self, directory: Path | None = None) -> Path:
        if directory is None:
            directory = Path(os.environ.get("DECISION_LOG_DIR", DEFAULT_LOG_DIR))
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{self.consultation_id}.json"
        text = json.dumps(self.model_dump(), ensure_ascii=False, indent=2)
        path.write_bytes(text.encode("utf-8"))
        return path


def load_log(path: Path) -> DecisionLog:
    return DecisionLog.model_validate_json(Path(path).read_bytes())
