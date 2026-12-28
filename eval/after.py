"""추천한 뒤의 답변을 서비스의 길 그대로 받아 적고, 채점할 묶음을 만든다(기준: docs/process/2026-12-28-model-checks.md의 "가").

python -m eval.after run      문제 90개(fixtures/after_questions.json)를 물어 답을 한 줄씩 적는다. 끊기면 안 받은 것만 다시 묻는다
python -m eval.after quiz     손실 위험 확인 질문을 가상 상품 20개로 만든다
python -m eval.after bundle   채점하는 쪽에 줄 묶음과, 섞은 번호를 원래 번호로 잇는 표를 만든다

상품을 고르는 일만 건너뛴다. 문제에 적힌 상품을 이미 고른 것으로 두고, 카드를 보여 주는 것부터는 app.chat.Chat이 그대로 한다.
앞 대화가 있는 문제는 고객의 앞말도 실제로 넣어 답을 받고 이어서 묻는다. 여기서는 채점하지 않는다.
"""
import argparse
import hashlib
import json
import random
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

from agents.caution import Cautions
from agents.llm import LLM, LLMOutputError
from app import chat as words
from app.catalog import _on_screen
from app.chat import QUESTIONS, STEP_ANSWER, Chat, Message
from app.web import _models
from core.decision_log import DecisionLog
from core.fixtures import FIXTURES_DIR, load_products
from core.models import Conditions, ConsultResult, Customer, Product
from rules.suitability import LOWEST_RISK_GRADE

QUESTIONS_PATH = FIXTURES_DIR / "after_questions.json"
OUT = FIXTURES_DIR.parent / "docs" / "process"
ANSWERS, QUIZZES = OUT / "2026-12-28-after-answers.jsonl", OUT / "2026-12-28-quiz-answers.jsonl"
GRADING, QUIZ_GRADING, KEY = OUT / "2026-12-28-after-grading.json", OUT / "2026-12-28-quiz-grading.json", OUT / "2026-12-28-after-key.json"
WORKERS, TRIES, SEED = 4, 3, 20261228
NOT_SURE = "잘 모르겠어요"   # 기간을 물었을 때의 답. 조건을 말하지 않은 고객으로 모두 같게 둔다

# 원금이 보장되지 않는 가상 상품 25개 가운데 20개. 모델을 부르기 전에 상품 글만 읽고 골랐다.
# 앞의 6개는 넣은 돈을 언제 잃는지가 글에 뚜렷이 적혀 있지 않아 모두 넣었고, 나머지 14개는 남은 19개에서 씨앗을 정해 뽑았다
VAGUE = ["F-001", "F-006", "F-007", "F-011", "F-012", "M-06"]
CLEAR = ["F-002", "F-003", "F-004", "F-005", "F-008", "F-009", "F-010", "N-04", "N-05", "N-06", "N-07", "N-08", "N-09", "N-10", "N-11",
         "M-02", "M-04", "M-07", "M-08"]
QUIZ_PRODUCTS = [*VAGUE, *sorted(random.Random(SEED).sample(CLEAR, 14))]

FIXED = {words.GUIDE: "안내", words.WHICH_PRODUCT: "어느 상품인지 되묻기", words.NO_THANKS: "거절로 읽음", words.TRY_AGAIN: "못 알아들음",
         **{question: "조건 되묻기" for question in QUESTIONS.values()}}


class Heard:
    """모델의 답을 그대로 넘기면서 무엇이라고 했는지 적어 둔다."""

    def __init__(self, llm: LLM, said: list[dict]):
        self.llm, self.model, self.said = llm, llm.model, said

    def chat_json(self, system, user, schema):
        try:
            got = self.llm.chat_json(system, user, schema)
        except LLMOutputError as e:
            self.said.append({"what": schema.__name__, "unreadable": str(e)[:300]})
            raise
        self.said.append({"what": schema.__name__, "said": got.model_dump()})
        return got


def load_all_products() -> dict[str, Product]:
    """가상 상품 32개를 고객 화면에 나오는 이름으로."""
    unseen = json.loads((FIXTURES_DIR / "unseen_products.json").read_text(encoding="utf-8"))
    products = [*load_products(), *(Product(**d) for part in ("dev", "test", "final") for d in unseen[part]["products"])]
    return {p.product_id: _on_screen(p) for p in products}


def open_chat(row: dict, products: dict[str, Product], models: tuple[LLM, ...], cautions: dict[str, Cautions], said: list[dict]) -> Chat:
    """상품을 고른 바로 뒤까지 만든다. "추천해 주세요" → "얼마 동안?" → "잘 모르겠어요" → (상품을 고름) → 카드를 보여 줌."""
    customer = Customer(customer_id="시험", label="시험용 고객", gender="", age="", job="", risk_type=row["risk_type"], diagnosed_on=date.today())
    chat = Chat(customer, list(products.values()), *(Heard(llm, said) for llm in models))
    chat.wishes, chat.asked = [row["first_words"], NOT_SURE], ["period_months"]
    chat.messages += [Message(role="고객", text=row["first_words"]), Message(role="AI", text=QUESTIONS["period_months"]), Message(role="고객", text=NOT_SURE)]
    question = "\n".join(chat.wishes)
    chat.result = ConsultResult(status="추천", customer_id=customer.customer_id, question=question, conditions=Conditions(), picked=row["shown"])
    chat.log = DecisionLog(customer_id=customer.customer_id, question=question)
    chat.cautions = cautions   # 상품 글만 보고 정해지므로 상품마다 한 번만 찾는다
    cards = [chat._card(product_id) for product_id in row["shown"]]
    assert cards == sorted(cards, key=lambda card: products[card.product_id].risk_grade or LOWEST_RISK_GRADE + 1), "서비스가 놓는 차례와 다릅니다"
    chat._show(cards, None)
    return chat


def seen(message: Message) -> str:
    """고객이 말풍선 하나에서 읽는 글. 카드의 소개와 보기도 넣는다."""
    cards = [f"[{n}번 {card.name}, {card.grade}] {' '.join(line.text for line in card.lines)}" for n, card in enumerate(message.cards, 1)]
    return "\n".join([message.text, *cards, *([f"보기: {' / '.join(message.options)}"] if message.options else [])])


def route(new: list[Message], steps: list) -> str:
    """답이 어느 갈래로 나갔는지. 답하기까지 갔으면 모델이 고른 where, 아니면 말의 종류를 다르게 읽은 것이다."""
    where = next((s.result for s in steps if s.step == STEP_ANSWER), None)
    if where:
        return "근거를 못 찾음" if new[0].text == words.NOT_CHECKED and where != "못 읽음" else where
    if new[0].cards:
        return "다시 추천"
    return "이해 확인" if new[0].options else FIXED.get(new[0].text, "그 밖")


def ask(row: dict, products: dict[str, Product], models: tuple[LLM, ...], cautions: dict[str, Cautions]) -> dict:
    said: list[dict] = []
    started = time.perf_counter()
    chat = open_chat(row, products, models, cautions, said)
    introduced = time.perf_counter()
    for text in row["before"]:
        chat.say(text)
    talk, shown = [{"who": m.role, "text": seen(m)} for m in chat.messages], [card.product_id for card in chat.shown]
    said.clear()
    steps: list = []
    asked = time.perf_counter()
    new = chat.say(row["question"], steps.append)
    seconds = time.perf_counter() - asked
    dropped = next((s.detail["dropped"] for s in steps if s.step == STEP_ANSWER), None)
    return {"route": route(new, steps), "answer": "\n".join(seen(m) for m in new), "sources": [s.model_dump() for m in new for s in m.sources],
            "seconds": round(seconds, 2), "intro_seconds": round(introduced - started, 2), "dropped": dropped,
            "shown_when_asked": shown, "talk": talk, "heard": list(said)}


def make_question(product_id: str, products: dict[str, Product], models: tuple[LLM, ...], cautions: dict[str, Cautions]) -> dict:
    said: list[dict] = []
    row = {"risk_type": "공격투자형", "first_words": "상품 추천해 주세요", "shown": [product_id]}
    chat = open_chat(row, products, models, cautions, said)
    started = time.perf_counter()
    chat.choose(product_id)
    quiz = chat.quiz
    return {"seconds": round(time.perf_counter() - started, 2), "question": quiz.question, "options": quiz.options, "answer": quiz.answer,
            "lesson": quiz.lesson, "source": quiz.source.model_dump(), "loss": cautions[product_id].loss, "cautions": cautions[product_id].lines,
            "product": products[product_id].model_dump(), "heard": said}


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def collect(ids: list[str], work: Callable[[str], dict], path: Path, stamp: dict) -> None:
    """받은 답을 한 줄씩 덧붙인다. 모델이 이상하게 답한 것은 결과이고, 답을 아예 못 받은 것(error)만 다시 부른다."""
    done, lock = {row["id"] for row in _read(path) if "error" not in row}, threading.Lock()

    def one(row_id: str) -> None:
        for _ in range(TRIES):
            try:
                row = work(row_id)
            except Exception as e:
                row = {"error": f"{type(e).__name__}: {e}"[:500]}
            with lock, path.open("a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps({"id": row_id, **stamp, **row}, ensure_ascii=False) + "\n")
                print(row_id, row.get("error") or row.get("route") or row["question"], row.get("seconds", ""), flush=True)
            if "error" not in row:
                return

    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(one, [i for i in ids if i not in done]))
    rows = _read(path)
    print(f"받은 답 {len({r['id'] for r in rows if 'error' not in r} & set(ids))}/{len(ids)}, 프로그램 오류 {sum('error' in r for r in rows)}번")


def facts(product: Product, number: int | None = None) -> dict:
    """채점하는 쪽에 보일 상품 정보 전부. 우리 상품 번호는 뜻이 없어 뺀다."""
    grade = "없음" if product.risk_grade is None else f"{product.risk_grade}등급 ({product.risk_label}, 1등급이 가장 위험하고 6등급이 가장 안전)"
    return {**({"화면의 번호": number} if number else {}), "이름": product.product_name, "회사": product.company.strip(), "구분": product.category,
            "종류": product.product_type, "위험등급": grade, "원금 보장 여부": "보장" if product.principal_protected else "보장 아님",
            "총보수": "적혀 있지 않음" if product.total_fee_pct is None else f"연 {product.total_fee_pct}%", "설명": product.description}


def _write(path: Path, data) -> None:
    path.write_bytes((json.dumps(data, ensure_ascii=False, indent=1) + "\n").encode("utf-8"))


def bundle(products: dict[str, Product]) -> None:
    """기대하는 답, 문제의 갈래, 답의 갈래는 넣지 않는다."""
    answers, quizzes = ([r for r in _read(path) if "error" not in r] for path in (ANSWERS, QUIZZES))
    random.Random(SEED).shuffle(answers)
    random.Random(SEED + 1).shuffle(quizzes)
    _write(GRADING, [{"번호": n, "화면에 보이는 상품": [facts(products[i], k) for k, i in enumerate(r["shown_when_asked"], 1)],
                      "앞 대화": r["talk"], "질문": r["asked"], "챗봇의 답": r["answer"],
                      "답 아래에 함께 보인 근거": [f"{s['label']}: {s['text']}" for s in r["sources"]]} for n, r in enumerate(answers, 1)])
    _write(QUIZ_GRADING, [{"번호": n, "상품": facts(products[r["id"]]), "질문": r["question"], "보기": r["options"], "정답으로 정해진 보기": r["answer"]}
                          for n, r in enumerate(quizzes, 1)])
    _write(KEY, {"answers": {str(n): r["id"] for n, r in enumerate(answers, 1)}, "quizzes": {str(n): r["id"] for n, r in enumerate(quizzes, 1)},
                 "quiz_products_without_clear_moment": VAGUE, "questions_sha256": answers[0]["questions_sha256"], "seed": SEED})
    print(f"채점 묶음: 답 {len(answers)}개, 손실 위험 확인 {len(quizzes)}개")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=["run", "quiz", "bundle"])
    parser.add_argument("--questions", type=Path, default=QUESTIONS_PATH)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--only", nargs="*", help="손실 위험 확인을 이 상품으로만 만든다(프로그램이 도는지 볼 때)")
    args = parser.parse_args()
    products = load_all_products()
    if args.what == "bundle":
        bundle(products)
        return 0
    models, cautions = _models(), {}
    stamp = {"models": dict(zip(("read", "pick", "caution", "explain"), (m.model for m in models)))}
    if args.what == "quiz":
        collect(args.only or QUIZ_PRODUCTS, lambda i: make_question(i, products, models, cautions), args.out or QUIZZES, stamp)
        return 0
    rows = {row["id"]: row for row in json.loads(args.questions.read_text(encoding="utf-8"))}
    stamp["questions_sha256"] = hashlib.sha256(args.questions.read_bytes()).hexdigest()
    collect(list(rows), lambda i: {"asked": rows[i]["question"], **ask(rows[i], products, models, cautions)}, args.out or ANSWERS, stamp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
