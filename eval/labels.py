"""AI Hub 라벨(질문과 정답 상품 이름)을 읽는다."""
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from core.models import RiskType

# 질문에 먼저 나오는 단어가 아니라 이 순서로 확인한다 (계획서 Task 6).
RISK_WORDS: list[RiskType] = ["공격투자형", "적극투자형", "위험중립형", "안정추구형", "안정형"]


class Label(BaseModel):
    question: str
    risk_type: RiskType | None
    gold_names: list[str]


def _risk_type(question: str) -> RiskType | None:
    """질문에서 가장 먼저 나오는 5단계 단어. 같은 위치면 긴 단어(안정추구형)가 이긴다."""
    found = [(question.find(word), i, word) for i, word in enumerate(RISK_WORDS) if word in question]
    return min(found)[2] if found else None


def _gold_names(value) -> list[str]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return [value]
        if isinstance(value, str):
            return [value]
    return [str(name) for name in value]


def load_labels(data_dir: Path, split: Literal["Training", "Validation"]) -> list[Label]:
    root = Path(data_dir) / split / "02.라벨링데이터"
    labels: list[Label] = []
    for path in sorted(root.rglob("*.json")):
        if "투자성향" not in str(path.relative_to(root)):
            continue
        record = json.loads(path.read_text(encoding="utf-8-sig"))
        question = record["question"]
        labels.append(Label(question=question, risk_type=_risk_type(question),
                            gold_names=_gold_names(record["product_names"])))
    return labels
