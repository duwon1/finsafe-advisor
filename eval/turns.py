"""고객이 한 말의 종류를 얼마나 맞게 읽는지 잰다: python -m eval.turns

예문(fixtures/turn_questions.json)과 정답은 AI가 썼다. 사람이 확인하지 않았다.
"""
import json

from agents.llm import OllamaLLM
from agents.turn import read_turn
from core.fixtures import FIXTURES_DIR


def main() -> None:
    rows, right = json.loads((FIXTURES_DIR / "turn_questions.json").read_text(encoding="utf-8")), 0
    llm = OllamaLLM()
    for row in rows:
        turn = read_turn(row["text"], row["last"], row["shown"], llm)
        ok = turn.kind == row["kind"] and (row["number"] is None or turn.product_number == row["number"])
        right += ok
        if not ok:
            print(f"틀림: {row['text']} → {turn.kind} {turn.product_number or ''} (정답 {row['kind']} {row['number'] or ''})")
    print(f"{right}/{len(rows)}")


if __name__ == "__main__":
    main()
