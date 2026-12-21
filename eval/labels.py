"""AI Hub 라벨(질문과 정답 상품 이름)을 읽는다."""
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from core.catalog import normalize_name
from core.models import RiskType

# 이 순서는 참고용일 뿐, 질문에서 가장 먼저 나오는 단어를 고른다.
RISK_WORDS: list[RiskType] = ["공격투자형", "적극투자형", "위험중립형", "안정추구형", "안정형"]


class Label(BaseModel):
    question: str
    risk_type: RiskType | None
    gold_names: list[str]


def _risk_type(question: str) -> RiskType | None:
    """공백을 모두 지운 질문에서 가장 먼저 나오는 5단계 단어."""
    text = normalize_name(question)
    found = [(text.find(word), word) for word in RISK_WORDS if word in text]
    return min(found)[1] if found else None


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
