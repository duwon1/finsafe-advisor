"""저장소의 .env에 적은 설정을 읽는다. 이미 정해진 것은 바꾸지 않는다(버셀에서는 버셀 화면에 적은 것이 쓰인다)."""
import os
from pathlib import Path

ENV_PATH = Path(__file__).resolve().parent.parent / ".env"


def load_env(path: Path = ENV_PATH) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():   # 메모장이 맨 앞에 BOM을 붙일 때가 있다
        name, _, value = line.partition("=")
        value = value.strip().strip("\"'")
        if value and not name.lstrip().startswith("#"):
            os.environ.setdefault(name.strip(), value)
