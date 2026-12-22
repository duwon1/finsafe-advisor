import inspect
import json
import os
import threading
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from ollama import ResponseError
from pydantic import ValidationError

from agents.extractor import condition_numbers
from agents.llm import NUM_CTX, NUM_PREDICT, LLMOutputError
from agents.recommender import RECOMMEND_SYSTEM_PROMPT, RecommenderOutput
from core.models import Conditions, Product, Reason
from eval.exam import ExamItem, save_items
from eval.labels import Label
from eval.score import CondRow, _file_hash
from finetune import build, shuffle
from finetune.build import JUDGE_SYSTEM_PROMPT, REASON_SYSTEM_PROMPT, TOPUP_SYSTEM_PROMPT
from finetune.sft import SftExample, exam_user_prompt, format_answer, reason_problem, render_prompt

DESC = {
    "P1": "이 펀드는 국내 우량 채권에 투자하여 안정적인 이자 수익을 추구합니다 환매는 매일 가능합니다",
    "P2": "단기 국공채와 예금에 나누어 투자하며 만기가 짧아 금리 변동의 영향이 작습니다 보수는 낮은 편입니다",
    "P3": "머니마켓 상품으로 하루만 맡겨도 이자가 쌓이는 구조를 가지고 있는 상품입니다",
    "X-BAD": "주식 시장에 집중 투자하여 큰 수익을 노리는 공격적인 상품입니다 손실 위험이 큽니다",
}
QUOTE = {"P1": "국내 우량 채권에 투자하여 안정적인 이자 수익을 추구합니다",
         "P2": "만기가 짧아 금리 변동의 영향이 작습니다",
         "P3": "하루만 맡겨도 이자가 쌓이는 구조를 가지고"}
OTHER_QUOTE = {"P1": "환매는 매일 가능합니다", "P2": "단기 국공채와 예금에 나누어 투자하며", "P3": "머니마켓 상품으로 하루만"}
TEXT = {"P1": "크게 잃고 싶지 않은 돈을 맡기기에 부담이 작은 편입니다.",
        "P2": "곧 쓸 돈이라 시장이 움직여도 덜 흔들리는 점이 잘 맞습니다.",
        "P3": "언제 꺼내 쓸지 모르는 여윳돈을 잠시 두기에 알맞습니다."}
MORE = ["큰 기복 없이 차분하게 굴리고 싶은 마음에 어울립니다.",
        "투자가 처음이어도 구조를 이해하기 쉬운 편입니다.",
        "살림 계획을 세우는 데 도움이 되는 선택지입니다."]
PRODUCTS = [Product(product_id=pid, category="증권", product_type="채권형", product_name=f"{pid} 이름",
                    company="", risk_grade=1 if pid == "X-BAD" else 6, description=text)
            for pid, text in DESC.items()]
BY_ID = {p.product_id: p for p in PRODUCTS}
BAD_QUOTE = "원문에 전혀 없는 인용구입니다 아무리 봐도"


def item(item_id="i1", gold=("P1", "P3"), question="안전한 상품 알려줘") -> ExamItem:
    return ExamItem(item_id=item_id, question=question, risk_type="안정형", gold_ids=list(gold),
                    candidate_ids=["P3", "X-BAD", "P1", "P2"], unsuitable_ids=["X-BAD"])


TRAIN = [item("비밀id-1"), item("비밀id-2", gold=("P2",), question="여섯 달 맡길 비밀질문")]
TUNE = [item("비밀id-3", gold=("P3",), question="설정용 비밀질문")]
DEV = [item("비밀id-4", gold=("P1",), question="개발용 비밀질문")]
SECRETS = ("비밀", "안전한 상품", "이름", "P1", "P2", "P3", "X-BAD", *TEXT.values(), *QUOTE.values())


def rec(pid, text=None, quote=None, reasons=None):
    reasons = reasons or [(text or TEXT.get(pid, "살펴볼 만한 점이 여럿 있는 상품입니다."), quote or QUOTE.get(pid, BAD_QUOTE))]
    return {"product_id": pid, "reasons": [{"text": t, "quote": q} for t, q in reasons]}


def answer(*recs):
    return {"recommendations": list(recs)}


def shown_ids(user: str) -> list[str]:
    return [line[len("- 상품 ID: "):] for line in user.splitlines() if line.startswith("- 상품 ID: ")]


def good(temperature, system, user):
    """보여 준 상품마다 통과할 이유를 하나씩 쓰고, 심판이면 모두 참이라고 답한다."""
    if system == JUDGE_SYSTEM_PROMPT:
        return {"verdicts": [True] * user.count("인용: ")}
    return answer(*(rec(pid) for pid in shown_ids(user)))


class Ollama:
    """OllamaLLM 자리에 끼우는 것. script(온도, system, user)가 답을 정하고 부른 기록이 calls에 모인다."""

    def __init__(self, script=good, model="base"):
        self.script, self.model, self.calls = script, model, []

    def __call__(self, temperature=0.0):
        return FakeModel(self, temperature)

    def temperatures(self):
        return [call[0] for call in self.calls]


class FakeModel:
    def __init__(self, owner, temperature):
        self.owner, self.temperature, self.model = owner, temperature, owner.model

    def chat_json(self, system, user, schema):
        self.owner.calls.append((self.temperature, system, user))
        response = self.owner.script(self.temperature, system, user)
        try:
            if isinstance(response, str):
                return schema.model_validate_json(response)
            return schema.model_validate(response)
        except ValidationError as error:
            raise LLMOutputError(str(error)) from error


def write_conditions(folder: Path, name: str, items, model="base"):
    exam = _file_hash(folder / f"{name}.jsonl")
    with open(folder / f"{name}.conditions.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for it in items:
            f.write(CondRow(item_id=it.item_id, model=model, format_error=False, exam=exam,
                            conditions=Conditions(period_months=6)).model_dump_json() + "\n")


@pytest.fixture
def env(monkeypatch, tmp_path):
    out = tmp_path / "exam"
    out.mkdir()
    for name, items in (("train", TRAIN), ("tune", TUNE), ("dev", DEV)):
        save_items(out / f"{name}.jsonl", items)
        write_conditions(out, name, items)
    monkeypatch.setenv("EXAM_DIR", str(out))
    monkeypatch.setattr(build, "aihub_data_dir", lambda: tmp_path)
    monkeypatch.setattr(build, "load_aihub_securities", lambda d: PRODUCTS)
    monkeypatch.setattr(build, "load_labels", lambda d, split: [
        Label(question="검증용 비밀질문", risk_type=None, gold_names=[])] if split == "Validation" else [])
    monkeypatch.setattr(build, "MIN_TRAIN", 1)
    monkeypatch.setattr(build, "MIN_TUNE", 1)
    return out


def fake_render(llm, system, user):
    return render_prompt(system, user)


def run(*argv, llm=None, render=fake_render, sleep=lambda seconds: None) -> int:
    return build.main(list(argv), make_llm=llm or Ollama(), render=render, sleep=sleep)


def rows(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def output(capsys) -> dict:
    """화면에는 집계 한 줄뿐이고 자료 내용은 어디에도 없다."""
    captured = capsys.readouterr()
    assert len(captured.out.strip().splitlines()) == 1
    for secret in SECRETS:
        assert secret not in captured.out + captured.err
    return json.loads(captured.out)


# ---- 만들기 ----

def test_generation_shows_only_gold_products_in_candidate_order(env, capsys):
    llm = Ollama()
    assert run("generate", "--set", "train", llm=llm) == 0
    out = output(capsys)
    assert out["set"] == "train" and out["n"] == 2 and out["made"] == 2 and out["second_calls"] == 0
    assert llm.temperatures() == [0.0, 0.0]
    _, system, user = llm.calls[0]
    assert system == REASON_SYSTEM_PROMPT
    assert shown_ids(user) == ["P3", "P1"]
    golds_only = TRAIN[0].model_copy(update={"candidate_ids": ["P3", "P1"]})
    assert user == exam_user_prompt(golds_only, Conditions(period_months=6), BY_ID)
    first = rows(env / "sft" / "train.raw.jsonl")[0]
    assert first["item_id"] == "비밀id-1" and first["second"] is None and first["model"] == "base"
    assert first["first"] == {"recommendations": [rec("P3"), rec("P1")], "format_error": False}
    assert first["exam"] == _file_hash(env / "train.jsonl") and first["prompt"] and first["code"]


def test_system_prompt_is_the_agreed_text():
    assert REASON_SYSTEM_PROMPT == """당신은 금융 상담 보조 도구입니다. 아래 상품은 모두 이 고객에게 권하기로 이미 정해졌습니다. 상품마다 권하는 이유를 쓰세요.
- 모든 상품을 하나도 빠뜨리지 말고, 주어진 순서대로 쓰세요.
- 상품마다 reasons에 이유를 2~3개 쓰세요.
- text는 고객의 상황(목적, 기간, 금액, 투자성향)과 상품의 특징을 이어서 자기 말로 쓴 한 문장입니다. 상품 설명을 그대로 옮기지 마세요.
- quote에는 그 이유를 뒷받침하는 구절을 상품 설명에서 글자 그대로 베껴 쓰세요.
- 원금 보장, 확정 수익 같은 단정 표현을 쓰지 마세요.
- 숫자는 상품 설명에 적힌 그대로 쓰세요.
JSON으로만 답하세요."""


@pytest.mark.parametrize("first", [
    answer(rec("P3")),                                   # 하나가 빠졌다
    answer(rec("P3"), rec("P1", quote=BAD_QUOTE)),       # 규칙을 통과한 이유가 없다
    "이건 JSON이 아닙니다"])
def test_second_call_is_warmer_and_fills_the_gap(env, capsys, first):
    llm = Ollama(lambda temperature, system, user: good(temperature, system, user) if temperature else first)
    assert run("generate", "--set", "train", "--limit", "1", llm=llm) == 0
    assert output(capsys)["second_calls"] == 1
    assert llm.temperatures() == [0.0, 0.3]
    assert llm.calls[0][1:] == llm.calls[1][1:]          # 같은 글을 온도만 바꿔 보낸다
    raw = rows(env / "sft" / "train.raw.jsonl")[0]
    assert raw["first"]["format_error"] is (first == "이건 JSON이 아닙니다")
    assert raw["second"]["recommendations"] == [rec("P3"), rec("P1")]


def test_limit_and_resume_do_not_repeat_finished_items(env, capsys):
    assert run("generate", "--set", "train", "--limit", "1") == 0
    out = output(capsys)
    assert out["n"] == 1 and out["made"] == 1
    llm = Ollama()
    assert run("generate", "--set", "train", llm=llm) == 0
    out = output(capsys)
    assert out["n"] == 2 and out["made"] == 1 and len(llm.calls) == 1
    again = Ollama()
    assert run("generate", "--set", "train", llm=again) == 0
    assert again.calls == [] and output(capsys)["made"] == 0
    assert [r["item_id"] for r in rows(env / "sft" / "train.raw.jsonl")] == ["비밀id-1", "비밀id-2"]


def fails_on(word, error, times=10**9):
    """word가 든 글에는 처음 times번 error를 낸다."""
    left = [times]

    def script(temperature, system, user):
        if word in user and left[0]:
            left[0] -= 1
            raise error
        return good(temperature, system, user)
    return Ollama(script)


SERVER_ERRORS = [ConnectionError("끊김"), httpx.ReadError("끊김"), httpx.RemoteProtocolError("끊김"),
                 httpx.ReadTimeout("끊김"), ResponseError("끊김", 500), json.JSONDecodeError("끊김", "", 0)]


@pytest.mark.parametrize("error", SERVER_ERRORS)
def test_a_short_failure_is_retried_after_a_wait(env, capsys, error):
    waits = []
    llm = fails_on("안전한 상품", error, times=2)
    assert run("generate", "--set", "train", llm=llm, sleep=waits.append) == 0
    assert waits == [5, 30] and len(llm.calls) == 4
    assert output(capsys)["failed"] == 0


@pytest.mark.parametrize("error", SERVER_ERRORS)
def test_a_failing_item_is_left_for_later_and_the_rest_goes_on(env, capsys, error):
    waits = []
    assert run("generate", "--set", "train", llm=fails_on("안전한 상품", error), sleep=waits.append) == 1
    assert waits == [5, 30]
    out = output(capsys)
    assert out["failed"] == 1 and out["made"] == 1
    failed, made = rows(env / "sft" / "train.raw.jsonl")
    assert failed["item_id"] == "비밀id-1" and made["item_id"] == "비밀id-2" and made["failed"] is False
    assert failed["failed"] is True and failed["tries"] == 3 and failed["first"] is None
    llm = Ollama()
    assert run("generate", "--set", "train", llm=llm) == 0
    out = output(capsys)
    assert len(llm.calls) == 1 and out["failed"] == 0 and out["made"] == 1 and out["second_added"] == 0
    assert run("finalize", "--set", "train") == 0
    assert output(capsys)["dropped"] == {}
    assert [e.item_id for e in finalized(env)] == ["비밀id-1", "비밀id-2"]


def test_a_failed_second_call_keeps_the_first_and_is_retried(env, capsys):
    def script(temperature, system, user):
        if temperature:
            raise ConnectionError("끊김")
        return answer(rec("P3"))

    for tries in (3, 6):
        assert run("generate", "--set", "train", "--limit", "1", llm=Ollama(script)) == 1
        row, = rows(env / "sft" / "train.raw.jsonl")
        assert row["failed"] is True and row["tries"] == tries
        assert row["first"]["recommendations"] == [rec("P3")] and row["second"] is None
    llm = Ollama()
    assert run("generate", "--set", "train", "--limit", "1", llm=llm) == 0
    row, = rows(env / "sft" / "train.raw.jsonl")
    assert llm.temperatures() == [0.3] and row["failed"] is False and row["second"] is not None


def test_failed_items_are_retried_last(env, capsys):
    many_items(env, 4)
    assert run("generate", "--set", "train", "--limit", "2", llm=fails_on("비밀질문 0번", ConnectionError("끊김"))) == 1
    llm = Ollama()
    assert run("generate", "--set", "train", llm=llm) == 0
    assert ["2번" in llm.calls[0][2], "3번" in llm.calls[1][2], "0번" in llm.calls[2][2]] == [True] * 3
    assert len(llm.calls) == 3


@pytest.mark.parametrize("extra,stop", [([0], False), ([], True)])
@pytest.mark.parametrize("step", ["generate", "judge"])
def test_up_to_ten_items_that_could_not_be_made_are_dropped(env, capsys, step, extra, stop):
    """14문항 중 10개 또는 11개가 끝내 실패한다. 잇달아 5개는 아니다."""
    many_items(env, 14)
    alive = [f"비밀질문 {n}번" for n in (3, 7, 11, *extra)]

    def script(temperature, system, user):
        if (system == JUDGE_SYSTEM_PROMPT) == (step == "judge") and not any(word in user for word in alive):
            raise ConnectionError("끊김")
        return good(temperature, system, user)

    assert run("generate", "--set", "train", llm=Ollama(script)) == (1 if step == "generate" else 0)
    capsys.readouterr()
    argv = ["finalize", "--set", "train"] + ["--judge"] * (step == "judge")
    assert run(*argv, llm=Ollama(script)) == (1 if stop else 0)
    report = output(capsys)
    lost = 14 - len(alive)
    assert report["dropped"] == {"만들지 못함": lost} and report["kept"] == len(alive)
    assert report["not_generated"] == 0 and report["stop"] is stop
    assert build.MAX_NOT_MADE == 10


def test_ollama_client_gives_up_after_five_minutes():
    llm = build.timed_ollama(temperature=0.3)
    assert llm.client._client.timeout == httpx.Timeout(300)
    assert llm.temperature == 0.3 and llm.model == build.OllamaLLM().model
    assert inspect.signature(build.main).parameters["make_llm"].default is build.timed_ollama


def many_items(env, count):
    many = [item(f"비밀id-{n}", question=f"비밀질문 {n}번") for n in range(count)]
    save_items(env / "train.jsonl", many)
    write_conditions(env, "train", many)


def test_five_failures_in_a_row_stop_the_run(env, capsys):
    many_items(env, 9)
    llm = fails_on("비밀질문", ConnectionError("끊김"))
    assert run("generate", "--set", "train", llm=llm) == 1
    captured = capsys.readouterr()
    assert captured.out == "" and len(llm.calls) == 5 * 3
    assert "5개" in captured.err and "끊김" in captured.err and "비밀" not in captured.err
    assert not (env / "sft" / "build.lock").exists()
    assert [r["failed"] for r in rows(env / "sft" / "train.raw.jsonl")] == [True] * 5
    assert run("finalize", "--set", "train") == 1          # 해 보지도 않은 문항이 남아 있으면 막는다
    assert output(capsys)["not_generated"] == 4


def test_failures_with_a_success_between_do_not_stop_the_run(env, capsys):
    many_items(env, 9)

    def script(temperature, system, user):
        if "비밀질문 4번" not in user:
            raise ConnectionError("끊김")
        return good(temperature, system, user)

    assert run("generate", "--set", "train", llm=Ollama(script)) == 1
    out = output(capsys)
    assert out["made"] == 1 and out["failed"] == 8


def test_tail_cut_inside_a_character_is_made_again(env, capsys):
    assert run("generate", "--set", "train") == 0
    path = env / "sft" / "train.raw.jsonl"
    whole = path.read_bytes()
    second = whole.index(b"\n") + 1
    cut = whole.index("곧".encode(), second) + 1          # 한글 한 글자의 가운데
    path.write_bytes(whole[:cut])
    llm = Ollama()
    assert run("generate", "--set", "train", llm=llm) == 0
    assert len(llm.calls) == 1 and path.read_bytes() == whole


def test_resume_refuses_rows_made_from_other_inputs(env, capsys, monkeypatch):
    assert run("generate", "--set", "train", "--limit", "1") == 0
    capsys.readouterr()

    def refused(word, llm=None):
        llm = llm or Ollama()
        assert run("generate", "--set", "train", llm=llm) == 1
        captured = capsys.readouterr()
        assert captured.out == "" and word in captured.err and llm.calls == []

    with monkeypatch.context() as patch:
        patch.setattr(build, "REASON_SYSTEM_PROMPT", REASON_SYSTEM_PROMPT + " ")
        refused("지시문")
    with monkeypatch.context() as patch:
        changed = [p.model_copy(update={"description": p.description + "."}) for p in PRODUCTS]
        patch.setattr(build, "load_aihub_securities", lambda d: changed)
        refused("지시문")
    write_conditions(env, "train", TRAIN, model="other")
    refused("모델", Ollama(model="other"))
    save_items(env / "train.jsonl", [TRAIN[1], TRAIN[0]])
    write_conditions(env, "train", TRAIN)
    refused("문제 파일")


def test_duplicate_or_unknown_raw_rows_are_errors(env, capsys):
    assert run("generate", "--set", "train") == 0
    capsys.readouterr()
    path = env / "sft" / "train.raw.jsonl"
    whole = path.read_text(encoding="utf-8")
    for text, word in ((whole + whole, "겹치는"), (whole.replace("비밀id-2", "비밀id-모름"), "없는 문항")):
        path.write_text(text, encoding="utf-8", newline="\n")
        assert run("finalize", "--set", "train") == 1
        captured = capsys.readouterr()
        assert captured.out == "" and word in captured.err and "비밀" not in captured.err


def test_a_saved_item_gets_its_second_call_when_the_rules_became_stricter(env, capsys, monkeypatch):
    assert run("generate", "--set", "train") == 0
    capsys.readouterr()
    before = rows(env / "sft" / "train.raw.jsonl")

    def strict(reason, product, numbers, ids, seen):
        return "새 규칙" if reason.text == TEXT["P1"] else reason_problem(reason, product, numbers, ids, seen)

    monkeypatch.setattr(build, "reason_problem", strict)
    llm = Ollama(lambda t, s, u: answer(rec("P1", MORE[0])))
    assert run("generate", "--set", "train", llm=llm) == 0
    assert llm.temperatures() == [0.3]                    # 첫 번째 답은 다시 만들지 않는다
    out = output(capsys)
    assert out["made"] == 0 and out["second_added"] == 1 and out["second_calls"] == 1
    after = rows(env / "sft" / "train.raw.jsonl")
    assert [r["item_id"] for r in after] == ["비밀id-1", "비밀id-2"]
    assert after[0]["first"] == before[0]["first"] and after[1] == before[1]
    assert after[0]["second"]["recommendations"] == [rec("P1", MORE[0])]
    again = Ollama()
    assert run("generate", "--set", "train", llm=again) == 0
    assert again.calls == []


@pytest.mark.parametrize("command", [("generate", "--set", "train"), ("finalize", "--set", "train")])
def test_only_one_run_at_a_time(env, capsys, command):
    assert run("generate", "--set", "train") == 0
    capsys.readouterr()
    lock = env / "sft" / "build.lock"
    assert not lock.exists()                              # 끝나면 스스로 지운다
    lock.write_text("4242", encoding="utf-8")
    llm = Ollama()
    assert run(*command, llm=llm) == 1
    captured = capsys.readouterr()
    assert captured.out == "" and llm.calls == []
    assert "4242" in captured.err and str(lock) in captured.err and "지우" in captured.err
    assert lock.read_text(encoding="utf-8") == "4242"     # 남의 잠금은 지우지 않는다


def test_lock_holds_the_pid_while_running(env, capsys):
    seen = []

    def script(temperature, system, user):
        seen.append((env / "sft" / "build.lock").read_text(encoding="utf-8"))
        return good(temperature, system, user)

    assert run("generate", "--set", "train", llm=Ollama(script)) == 0
    assert set(seen) == {str(os.getpid())}


def test_changed_code_does_not_block_the_resume(env, capsys, monkeypatch):
    assert run("generate", "--set", "train", "--limit", "1") == 0
    monkeypatch.setattr(build, "_code_fingerprint", lambda: "다른 코드")
    llm = Ollama()
    assert run("generate", "--set", "train", llm=llm) == 0
    assert len(llm.calls) == 1


@pytest.mark.parametrize("command", [("generate", "--set", "train"), ("finalize", "--set", "train")])
def test_conditions_must_exist_for_every_item(env, capsys, command):
    assert run("generate", "--set", "train") == 0
    capsys.readouterr()
    write_conditions(env, "train", TRAIN[:1])
    assert run(*command) == 1
    captured = capsys.readouterr()
    assert captured.out == "" and "1개" in captured.err and "비밀" not in captured.err
    (env / "train.conditions.jsonl").unlink()
    assert run(*command) == 1
    captured = capsys.readouterr()
    assert "train.conditions.jsonl" in captured.err and "--extract-only" in captured.err


@pytest.mark.parametrize("gold", [("P1", "X-BAD"), ("P1", "없는-상품")])
def test_gold_that_cannot_be_recommended_stops_before_any_call(env, capsys, gold):
    save_items(env / "train.jsonl", [TRAIN[0], item("비밀id-9", gold=gold, question="다른 비밀질문")])
    write_conditions(env, "train", [TRAIN[0], item("비밀id-9")])
    llm = Ollama()
    assert run("generate", "--set", "train", llm=llm) == 1
    captured = capsys.readouterr()
    assert llm.calls == [] and "정답" in captured.err and "비밀" not in captured.err


def test_progress_is_one_aggregate_line(env, capsys, monkeypatch):
    monkeypatch.setattr(build, "PROGRESS_EVERY", 2)
    assert run("generate", "--set", "train") == 0
    err = capsys.readouterr().err
    assert len(err.strip().splitlines()) == 1 and "2/2" in err and "비밀" not in err


# ---- 여러 문항을 동시에 ----

class Meter:
    """동시에 몇 번 불렸는지 잰다."""

    def __init__(self):
        self.lock, self.now, self.most = threading.Lock(), 0, 0

    def __call__(self, temperature, system, user):
        with self.lock:
            self.now += 1
            self.most = max(self.most, self.now)
        time.sleep(0.02)
        with self.lock:
            self.now -= 1
        return good(temperature, system, user)


@pytest.mark.parametrize("argv,workers", [([], 1), (["--workers", "3"], 3)])
def test_no_more_than_n_items_run_at_once(env, capsys, argv, workers):
    many_items(env, 9)
    for command in (["generate"], ["finalize", "--judge"]):
        meter = Meter()
        assert run(*command, "--set", "train", *argv, llm=Ollama(meter)) == 0
        assert meter.most == workers and output(capsys)["workers"] == workers


@pytest.mark.parametrize("command", [["generate"], ["finalize", "--judge"]])
def test_items_really_overlap(env, capsys, command):
    many_items(env, 6)
    if command[0] == "finalize":
        assert run("generate", "--set", "train") == 0
        capsys.readouterr()
    together = threading.Barrier(3, timeout=10)           # 셋이 함께 와야 지나간다

    def script(temperature, system, user):
        together.wait()
        return good(temperature, system, user)

    assert run(*command, "--set", "train", "--workers", "3", llm=Ollama(script)) == 0
    assert output(capsys)["n"] == 6


def test_calls_of_one_item_stay_in_order_and_only_the_main_thread_writes(env, capsys, monkeypatch):
    many_items(env, 8)
    append, writers = build._append, set()
    monkeypatch.setattr(build, "_append", lambda path, row: (writers.add(threading.current_thread()), append(path, row)))
    llm = Ollama(lambda t, s, user: good(t, s, user) if t else answer(rec("P3")))
    assert run("generate", "--set", "train", "--workers", "4", llm=llm) == 0
    assert output(capsys)["second_calls"] == 8 and writers == {threading.main_thread()}
    by_item: dict[str, list[float]] = {}
    for temperature, _, user in llm.calls:
        by_item.setdefault(user, []).append(temperature)
    assert list(by_item.values()) == [[0.0, 0.3]] * 8
    assert len(rows(env / "sft" / "train.raw.jsonl")) == 8


def test_a_failing_item_does_not_disturb_the_others_running_beside_it(env, capsys):
    many_items(env, 9)
    llm = fails_on("비밀질문 4번", ConnectionError("끊김"))
    assert run("generate", "--set", "train", "--workers", "4", llm=llm) == 1
    out = output(capsys)
    assert out["made"] == 8 and out["failed"] == 1
    raw = {r["item_id"]: r["failed"] for r in rows(env / "sft" / "train.raw.jsonl")}
    assert len(raw) == 9 and [k for k, failed in raw.items() if failed] == ["비밀id-4"]


@pytest.mark.parametrize("command", [["generate"], ["finalize", "--judge"]])
def test_five_failures_in_a_row_stop_all_workers(env, capsys, command):
    many_items(env, 30)
    if command[0] == "finalize":
        assert run("generate", "--set", "train") == 0
        capsys.readouterr()
    llm = fails_on("비밀질문", ConnectionError("끊김"))
    assert run(*command, "--set", "train", "--workers", "4", llm=llm) == 1
    captured = capsys.readouterr()
    assert captured.out == "" and "5개" in captured.err
    assert len({user for _, _, user in llm.calls}) <= 5 + 3   # 이미 돌던 것 말고는 새로 시작하지 않는다
    assert not (env / "sft" / "build.lock").exists()
    calls = len(llm.calls)
    time.sleep(0.05)
    assert len(llm.calls) == calls                        # 끝난 뒤에 남아 도는 것이 없다
    if command[0] == "generate":
        assert [r["failed"] for r in rows(env / "sft" / "train.raw.jsonl")] == [True] * 5


def test_failures_in_a_row_are_counted_as_they_finish(env, capsys):
    """먼저 시작한 0번이 실패 네 개 뒤에 성공하면 그때부터 다시 센다."""
    many_items(env, 9)
    fifth_started = threading.Event()

    def script(temperature, system, user):
        if "비밀질문 0번" in user:
            assert fifth_started.wait(10)
            return good(temperature, system, user)
        if "비밀질문 5번" in user:
            fifth_started.set()
            time.sleep(0.2)
        raise ConnectionError("끊김")

    assert run("generate", "--set", "train", "--workers", "2", llm=Ollama(script)) == 1
    out = output(capsys)
    assert out["made"] == 1 and out["failed"] == 8


def test_an_interrupt_leaves_only_complete_rows(env, capsys, monkeypatch):
    many_items(env, 9)
    append, count = build._append, [0]

    def interrupted(path, row):
        count[0] += 1
        if count[0] == 4:
            raise KeyboardInterrupt
        append(path, row)

    with monkeypatch.context() as patch:
        patch.setattr(build, "_append", interrupted)
        with pytest.raises(KeyboardInterrupt):
            run("generate", "--set", "train", "--workers", "3")
    assert len(rows(env / "sft" / "train.raw.jsonl")) == 3 and not (env / "sft" / "build.lock").exists()
    llm = Ollama()
    assert run("generate", "--set", "train", "--workers", "3", llm=llm) == 0
    assert len(llm.calls) == 6 and len(rows(env / "sft" / "train.raw.jsonl")) == 9


def test_finalize_gives_the_same_files_whatever_the_order(env, capsys):
    many_items(env, 12)
    assert run("generate", "--set", "train") == 0
    folder = env / "sft"
    raw = folder / "train.raw.jsonl"

    def slow(temperature, system, user):
        time.sleep(0.001 * (len(user) * 7 % 5) + 0.01 * ("비밀질문 0번" in user))
        verdicts = [True] * user.count("인용: ")
        return {"verdicts": verdicts if "비밀질문 3번" not in user else [False, *verdicts[1:]]}

    def result(workers):
        (folder / "train.judge.jsonl").unlink(missing_ok=True)
        assert run("finalize", "--set", "train", "--judge", "--workers", workers, llm=Ollama(slow)) == 0
        return [(folder / name).read_bytes() for name in ("train.sft.jsonl", "train.report.json", "review10.md")]

    first = result("1")
    lines = raw.read_bytes().splitlines(keepends=True)
    raw.write_bytes(b"".join(lines[::-1]))
    assert result("1") == first and result("4") == first
    assert [e.item_id for e in finalized(env)] == [f"비밀id-{n}" for n in range(12) if n != 3]


def test_saved_row_format_is_fixed():
    """지금 만들고 있는 자료를 이어 쓰려면 줄의 모양이 바뀌면 안 된다."""
    assert list(build.RawRow.model_fields) == [
        "item_id", "first", "second", "failed", "tries", "exam", "model", "prompt", "code"]
    assert list(build.JudgeRow.model_fields) == ["item_id", "key", "verdicts"]


# ---- 거르기 ----

def finalized(env, name="train") -> list[SftExample]:
    return [SftExample(**row) for row in rows(env / "sft" / f"{name}.sft.jsonl")]


def picks(example: SftExample):
    return RecommenderOutput.model_validate_json(example.answer).recommendations


def test_finalize_writes_the_scorer_prompt_and_answer_in_candidate_order(env, capsys):
    backwards = Ollama(lambda t, s, user: answer(*(rec(pid) for pid in reversed(shown_ids(user)))))
    assert run("generate", "--set", "train", llm=backwards) == 0
    capsys.readouterr()
    llm = Ollama()
    assert run("finalize", "--set", "train", llm=llm) == 0
    assert llm.calls == []                               # 심판이 없으면 모델을 부르지 않는다
    report = output(capsys)
    examples = finalized(env)
    assert [e.item_id for e in examples] == ["비밀id-1", "비밀id-2"]
    assert examples[0].prompt == render_prompt(
        RECOMMEND_SYSTEM_PROMPT, exam_user_prompt(TRAIN[0], Conditions(period_months=6), BY_ID))
    assert [r.product_id for r in picks(examples[0])] == ["P3", "P1"]
    assert examples[0].answer == format_answer(picks(examples[0]))
    assert report["n"] == 2 and report["kept"] == 2 and report["dropped"] == {} and report["stop"] is False
    assert report["not_generated"] == 0 and report["rejected_reasons"] == {} and report["judge"] is False
    assert report["mean_reasons_per_product"] == 1.0
    assert report["gold_counts"] == {"1": 1, "2": 1} and report["by_risk_type"] == {"안정형": 2}
    lengths = sorted(len(e.answer) for e in examples)
    assert report["answer_chars"] == {"median": sum(lengths) / 2, "max": lengths[1]}
    saved = json.loads((env / "sft" / "train.report.json").read_text(encoding="utf-8"))
    assert saved == {k: v for k, v in report.items() if k not in ("review", "workers")}
    content = (env / "sft" / "train.sft.jsonl").read_bytes()
    assert report["sha256"] == build._sha256(content) and report["lines"] == 2
    assert report["judge_format_errors"] == 0


def made_with(env, capsys, first, second=None):
    """첫 문항만 정한 답으로 만들고 거른 집계를 돌려준다."""
    def script(temperature, system, user):
        if len(shown_ids(user)) == 1:
            return good(temperature, system, user)
        return second if temperature else first

    assert run("generate", "--set", "train", llm=Ollama(script)) == 0
    capsys.readouterr()
    assert run("finalize", "--set", "train") == 0
    return output(capsys)


@pytest.mark.parametrize("first,second,why", [
    (answer(rec("P3")), answer(rec("P3")), "빠진 상품"),
    (answer(rec("P3"), rec("P1", quote=BAD_QUOTE)), answer(rec("P3")), "통과한 이유 없음"),
    ("깨진 답", "깨진 답", "형식 오류")])
def test_item_without_every_gold_is_dropped_and_counted(env, capsys, first, second, why):
    report = made_with(env, capsys, first, second)
    assert report["dropped"] == {why: 1} and report["kept"] == 1
    assert [e.item_id for e in finalized(env)] == ["비밀id-2"]


def test_two_calls_are_merged_first_call_first(env, capsys):
    other = MORE[0]
    report = made_with(env, capsys, answer(rec("P3")),
                       answer(rec("P3", other, OTHER_QUOTE["P3"]), rec("P1"), rec("P3")))
    assert report["dropped"] == {} and report["rejected_reasons"] == {"중복": 1}
    first = picks(finalized(env)[0])
    assert [r.product_id for r in first] == ["P3", "P1"]
    assert [r.text for r in first[0].reasons] == [TEXT["P3"], other]


def test_products_outside_the_gold_never_reach_the_answer(env, capsys):
    report = made_with(env, capsys, answer(rec("P2"), rec("X-BAD"), rec("지어낸-비밀"), rec("P3"), rec("P1")))
    assert [r.product_id for r in picks(finalized(env)[0])] == ["P3", "P1"]
    assert report["rejected_reasons"] == {"정답 아닌 상품": 3}


def test_at_most_three_reasons_and_quotes_become_the_source_text(env, capsys):
    loose = ["하루만맡겨도 이자가 쌓이는 '구조'를 가지",         # 띄어쓰기가 다르고 낱말 중간에서 끊겼다
             "머니마켓 상품으로 하루만", "하루만 맡겨도 이자가 쌓이는", "가지고 있는 상품입니다"]
    texts = [f"  {TEXT['P3']}\n", *MORE]
    made_with(env, capsys, answer(rec("P3", reasons=list(zip(texts, loose))), rec("P1")))
    reasons = picks(finalized(env)[0])[0].reasons
    assert [r.text for r in reasons] == [TEXT["P3"], *MORE[:2]]
    assert [r.quote for r in reasons] == [QUOTE["P3"], *loose[1:3]]


def test_reasons_resting_on_the_same_quote_count_once(env, capsys):
    reasons = [(TEXT["P3"], QUOTE["P3"]), (MORE[0], OTHER_QUOTE["P3"]), (MORE[1], QUOTE["P3"])]
    made_with(env, capsys, answer(rec("P3", reasons=reasons), rec("P1")))
    assert [r.text for r in picks(finalized(env)[0])[0].reasons] == [TEXT["P3"], MORE[0]]   # 쓴 차례도 그대로다


def test_reason_must_also_pass_with_the_stored_quote(env, capsys, monkeypatch):
    """인용을 원문으로 바꾼 뒤에 규칙에 걸리면 audit에서야 드러난다. 거를 때 미리 버린다."""
    def strict(reason, product, numbers, ids, seen):
        return "베낌" if reason.quote == QUOTE["P3"] else reason_problem(reason, product, numbers, ids, seen)

    monkeypatch.setattr(build, "reason_problem", strict)
    loose = "하루만 맡겨도 이자가 쌓이는 구조를 가지"
    first = answer(rec("P3", quote=loose), rec("P1"))
    assert made_with(env, capsys, first, first)["dropped"] == {"통과한 이유 없음": 1}


def test_too_few_or_unfinished_train_stops(env, capsys, monkeypatch):
    assert run("generate", "--set", "train", "--limit", "1") == 0
    capsys.readouterr()
    assert run("finalize", "--set", "train") == 1
    report = output(capsys)
    assert report["not_generated"] == 1 and report["kept"] == 1 and report["stop"] is True
    assert run("generate", "--set", "train") == 0
    capsys.readouterr()
    monkeypatch.setattr(build, "MIN_TRAIN", 3)
    assert run("finalize", "--set", "train") == 1
    report = output(capsys)
    assert report["not_generated"] == 0 and report["stop"] is True


def test_minimum_sizes():
    assert build.MIN_TRAIN == 1200 and build.MIN_TUNE == 66


def test_too_small_tune_stops(env, capsys, monkeypatch):
    assert run("generate", "--set", "tune") == 0
    capsys.readouterr()
    monkeypatch.setattr(build, "MIN_TUNE", 2)
    assert run("finalize", "--set", "tune") == 1
    assert output(capsys)["stop"] is True


def test_finalize_before_generate_is_an_error(env, capsys):
    assert run("finalize", "--set", "tune") == 1
    captured = capsys.readouterr()
    assert captured.out == "" and "generate" in captured.err


def test_review_file_is_readable_and_only_its_path_is_printed(env, capsys):
    assert run("generate", "--set", "train") == 0
    capsys.readouterr()
    assert run("finalize", "--set", "train") == 0
    path = env / "sft" / "review10.md"
    assert output(capsys)["review"] == str(path)
    text = path.read_text(encoding="utf-8")
    assert all(line.startswith("> ") for line in text.splitlines()[:3])
    for shown in ("안전한 상품 알려줘", "안정형", "P1 이름", TEXT["P1"], QUOTE["P1"]):
        assert shown in text
    assert run("generate", "--set", "tune") == 0
    capsys.readouterr()
    assert run("finalize", "--set", "tune") == 0
    assert "review" not in output(capsys)


def test_review_picks_ten(env, capsys):
    many_items(env, 14)
    assert run("generate", "--set", "train") == 0
    assert run("finalize", "--set", "train") == 0
    path = env / "sft" / "review10.md"
    first = path.read_text(encoding="utf-8")
    assert first.count("\n## ") == 10
    assert run("finalize", "--set", "train") == 0
    assert path.read_text(encoding="utf-8") == first     # 시드가 같으면 같은 10개


# ---- 심판 ----

def judged_by(verdicts):
    def script(temperature, system, user):
        return {"verdicts": verdicts} if system == JUDGE_SYSTEM_PROMPT else good(temperature, system, user)
    return Ollama(script)


def test_judge_rejects_reasons_and_is_not_asked_twice(env, capsys):
    assert run("generate", "--set", "train") == 0
    capsys.readouterr()

    def strict(temperature, system, user):
        assert system == JUDGE_SYSTEM_PROMPT and temperature == 0.0
        return {"verdicts": [True, False] if user.count("인용: ") == 2 else [True]}

    llm = Ollama(strict)
    assert run("finalize", "--set", "train", "--judge", llm=llm) == 0
    report = output(capsys)
    assert len(llm.calls) == 2                            # 문항마다 한 번
    assert report["judge"] is True and report["dropped"] == {"심판": 1} and report["rejected_reasons"] == {"심판": 1}
    user = llm.calls[0][2]
    assert "안전한 상품 알려줘" in user and "안정형" in user
    assert user.index(TEXT["P3"]) < user.index(QUOTE["P3"]) < user.index(TEXT["P1"])
    again = Ollama(strict)
    assert run("finalize", "--set", "train", "--judge", llm=again) == 0
    assert again.calls == [] and output(capsys) == report


def test_judge_is_asked_again_when_the_reasons_changed(env, capsys):
    assert run("generate", "--set", "train") == 0
    assert run("finalize", "--set", "train", "--judge") == 0
    path = env / "sft" / "train.raw.jsonl"
    path.write_text(path.read_text(encoding="utf-8").replace(TEXT["P1"], MORE[0]), encoding="utf-8", newline="\n")
    llm = Ollama()
    assert run("finalize", "--set", "train", "--judge", llm=llm) == 0
    assert len(llm.calls) == 1


REASONS = [Reason(text=TEXT[p], quote=QUOTE[p]) for p in ("P1", "P2")]


@pytest.mark.parametrize("verdicts", [[True], [True] * 3])
def test_wrong_number_of_verdicts_means_all_false(verdicts):
    assert build.judge("질문", "안정형", Conditions(), REASONS, judged_by(verdicts)()) is None
    assert build.judge("질문", "안정형", Conditions(), REASONS, judged_by([True, False])()) == [True, False]


def test_judge_schema_fixes_the_number_of_verdicts():
    seen = []

    class Spy:
        def chat_json(self, system, user, schema):
            seen.append(schema.model_json_schema()["properties"]["verdicts"])
            return schema.model_validate({"verdicts": [True, True]})

    build.judge("질문", "안정형", Conditions(), REASONS, Spy())
    assert seen[0]["minItems"] == seen[0]["maxItems"] == 2


def test_judge_format_errors_are_counted_apart_from_rejections(env, capsys):
    assert run("generate", "--set", "train") == 0
    capsys.readouterr()

    def script(temperature, system, user):
        return {"verdicts": [True] if user.count("인용: ") == 2 else [False]}

    for _ in range(2):                                    # 저장된 답으로 다시 돌려도 같다
        assert run("finalize", "--set", "train", "--judge", llm=Ollama(script)) == 1
        report = output(capsys)
        assert report["judge_format_errors"] == 1 and report["stop"] is True
        assert report["dropped"] == {"심판 형식 오류": 1, "심판": 1}
        assert report["rejected_reasons"] == {"심판 형식 오류": 2, "심판": 1}


def test_an_item_the_judge_could_not_answer_is_dropped_and_asked_next_time(env, capsys):
    assert run("generate", "--set", "train") == 0
    capsys.readouterr()
    assert run("finalize", "--set", "train", "--judge", llm=fails_on("안전한 상품", ConnectionError("끊김"))) == 0
    report = output(capsys)
    assert report["dropped"] == {"만들지 못함": 1} and report["kept"] == 1
    llm = Ollama()
    assert run("finalize", "--set", "train", "--judge", llm=llm) == 0
    assert len(llm.calls) == 1 and output(capsys)["kept"] == 2


def test_a_stopped_judge_pass_leaves_no_older_result(env, capsys):
    many_items(env, 9)
    assert run("generate", "--set", "train") == 0
    assert run("finalize", "--set", "train") == 0
    sft, report = env / "sft" / "train.sft.jsonl", env / "sft" / "train.report.json"
    assert sft.exists() and report.exists()
    down = fails_on("비밀질문", ConnectionError("끊김"))
    assert run("finalize", "--set", "train", "--judge", llm=down) == 1
    assert not sft.exists() and not report.exists()


def test_judge_stops_after_five_failures_in_a_row(env, capsys):
    many_items(env, 9)
    assert run("generate", "--set", "train") == 0
    capsys.readouterr()
    llm = fails_on("비밀질문", ConnectionError("끊김"))
    assert run("finalize", "--set", "train", "--judge", llm=llm) == 1
    assert len(llm.calls) == 5 * 3 and "5개" in capsys.readouterr().err


def test_judge_goes_on_when_a_success_comes_between_failures(env, capsys):
    many_items(env, 9)
    assert run("generate", "--set", "train") == 0
    capsys.readouterr()

    def script(temperature, system, user):
        if "비밀질문 4번" not in user:
            raise ConnectionError("끊김")
        return good(temperature, system, user)

    assert run("finalize", "--set", "train", "--judge", llm=Ollama(script)) == 0
    assert output(capsys)["dropped"] == {"만들지 못함": 8}
    assert len(rows(env / "sft" / "train.judge.jsonl")) == 1


def test_judge_sees_the_conditions_as_the_recommender_words_them(env, capsys):
    conditions = Conditions(purpose="노후 준비", period_months=36, amount_won=30_000_000)
    user = build.judge_user_prompt("질문", "안정형", conditions, REASONS)
    recommend = exam_user_prompt(TRAIN[0], conditions, BY_ID)
    for line in ("투자 목적: 노후 준비", "투자 기간(개월): 36", "투자 금액(원): 30000000"):
        assert line in user.splitlines() and line in recommend.splitlines()
    assert "투자 목적: 언급 없음" in build.judge_user_prompt("질문", "안정형", Conditions(), REASONS)
    for phrase in ("36개월과 3년, 3천만 원과 30000000원", "잘 맞습니다", "어울립니다", "맺음말", "어긋나는 상황"):
        assert phrase in JUDGE_SYSTEM_PROMPT


def judge_pairs():
    return [pair for case in build.load_judge_cases() for pair in case.pairs]


def test_judge_pairs_would_reach_the_judge():
    """규칙이 먼저 거르는 쌍으로는 심판을 시험할 수 없다."""
    for case in build.load_judge_cases():
        numbers = condition_numbers(case.question, case.conditions)
        seen: set[str] = set()
        for pair in case.pairs:
            product = Product(product_id="T-1", category="증권", product_type="채권형", product_name="가상 상품",
                              company="", risk_grade=6, description=pair.quote)
            reason = Reason(text=pair.text, quote=pair.quote)
            assert reason_problem(reason, product, numbers, [], seen) is None, pair.text


def test_judge_pairs_are_hard_and_give_no_pattern():
    pairs = judge_pairs()
    good_ones, bad = [p for p in pairs if p.supported], [p for p in pairs if not p.supported]
    assert len(good_ones) == len(bad) == 10
    kinds = Counter(p.kind for p in bad)
    assert set(kinds) == {"다른 주제", "지어낸 내용", "틀린 고객 상황"}
    assert kinds["다른 주제"] <= 3 and kinds["지어낸 내용"] >= 4 and kinds["틀린 고객 상황"] >= 2
    assert {p.quote for p in good_ones}.isdisjoint(p.quote for p in bad)
    assert len({p.text for p in pairs}) == 20
    cases = build.load_judge_cases()
    sizes = [len(case.pairs) for case in cases]
    assert max(sizes) >= 8 and len(set(sizes)) == len(sizes)
    assert all(sum(p.supported for p in case.pairs) * 2 != len(case.pairs) for case in cases)


def judge_script(wrong_good: int, missed_bad: int):
    """맞는 쌍 wrong_good개를 거짓이라 하고 엉뚱한 쌍 missed_bad개를 놓치는 심판."""
    truth = {pair.text: pair.supported for pair in judge_pairs()}
    flips = ([t for t, ok in truth.items() if ok][:wrong_good]
             + [t for t, ok in truth.items() if not ok][:missed_bad])

    def script(temperature, system, user):
        found = sorted((user.index(t), t) for t in truth if t in user)
        return {"verdicts": [truth[t] != (t in flips) for _, t in found]}
    return script


@pytest.mark.parametrize("wrong_good,missed_bad,adopt", [
    (0, 0, True), (1, 2, True), (3, 0, True), (4, 0, False), (0, 3, False), (2, 2, False)])
def test_judge_check_adoption_rule(capsys, wrong_good, missed_bad, adopt):
    assert run("judge-check", llm=Ollama(judge_script(wrong_good, missed_bad))) == (0 if adopt else 1)
    out = output(capsys)
    by_kind = out.pop("caught_by_kind")
    assert out == {"n": 20, "right": 20 - wrong_good - missed_bad, "bad": 10, "bad_caught": 10 - missed_bad,
                   "format_errors": 0, "adopt": adopt, "model": "base"}
    assert {kind: count["n"] for kind, count in by_kind.items()} == Counter(
        p.kind for p in judge_pairs() if not p.supported)
    assert sum(count["caught"] for count in by_kind.values()) == 10 - missed_bad


def test_judge_check_does_not_credit_a_broken_answer(capsys):
    assert run("judge-check", llm=judged_by([False])) == 1
    out = output(capsys)
    assert out["format_errors"] == len(build.load_judge_cases()) and out["adopt"] is False


# ---- 최종 점검 ----

# ---- 모자란 이유 채우기 ----

def filling(temperature, system, user):
    """처음에는 이유를 하나씩만 쓰고, 채우라고 하면 다른 구절로 하나를 더 쓴다."""
    if system == TOPUP_SYSTEM_PROMPT:
        return answer(*(rec(pid, MORE[int(pid[1]) - 1], OTHER_QUOTE[pid]) for pid in shown_ids(user)))
    return good(temperature, system, user)


def extras(env, name="train") -> list[dict]:
    return rows(env / "sft" / f"{name}.extra.jsonl")


def topups(llm: Ollama) -> list[tuple]:
    return [call for call in llm.calls if call[1] == TOPUP_SYSTEM_PROMPT]


def generated(env, capsys, script=good, name="train"):
    assert run("generate", "--set", name, llm=Ollama(script)) == 0
    capsys.readouterr()


def test_top_up_gives_every_product_a_second_reason(env, capsys):
    generated(env, capsys)
    raw = (env / "sft" / "train.raw.jsonl").read_bytes()
    llm = Ollama(filling)
    assert run("top-up", "--set", "train", llm=llm) == 0
    out = output(capsys)
    assert out["set"] == "train" and out["n"] == 2 and out["asked"] == 2 and out["failed"] == 0
    assert out["short_before"] == 3 and out["short_after"] == 0
    assert (env / "sft" / "train.raw.jsonl").read_bytes() == raw       # 처음 만든 원본은 그대로다
    assert [call[0] for call in topups(llm)] == [build.TOPUP_TEMPERATURE] * 2
    assert run("finalize", "--set", "train", "--judge", "--min-reasons", "2", llm=llm) == 0
    report = output(capsys)
    assert report["kept"] == 2 and report["min_reasons"] == 2 and report["mean_reasons_per_product"] == 2.0
    first = picks(finalized(env)[0])
    assert [r.product_id for r in first] == ["P3", "P1"]
    assert [r.text for r in first[0].reasons] == [TEXT["P3"], MORE[2]]
    assert [r.quote for r in first[0].reasons] == [QUOTE["P3"], OTHER_QUOTE["P3"]]


def test_top_up_shows_only_the_short_products_and_the_reasons_already_used(env, capsys):
    two = rec("P3", reasons=[(TEXT["P3"], QUOTE["P3"]), (MORE[2], OTHER_QUOTE["P3"])])
    generated(env, capsys, lambda t, s, user: answer(two, rec("P1")) if len(shown_ids(user)) == 2 else good(t, s, user))
    llm = Ollama(filling)
    assert run("top-up", "--set", "train", llm=llm) == 0
    assert output(capsys)["short_before"] == 2
    user = topups(llm)[0][2]
    assert shown_ids(user) == ["P1"]
    assert user.endswith(f"\n\n이미 쓴 이유:\n- P1: {TEXT['P1']}") and TEXT["P3"] not in user
    assert "안전한 상품 알려줘" in user


def test_top_up_prompt_is_the_agreed_text():
    assert TOPUP_SYSTEM_PROMPT == REASON_SYSTEM_PROMPT.replace("JSON으로만 답하세요.", """- 이미 쓴 이유가 있으면 그것과 다른 특징을 고르고, quote도 다른 구절로 고르세요.
- "가장", "더", "보다"처럼 다른 상품과 견주는 말을 쓰지 마세요.
- 손실이나 원금 비보장 같은 위험 안내는 이유로도 quote로도 쓰지 마세요.
JSON으로만 답하세요.""")


def test_top_up_replaces_reasons_the_judge_rejected(env, capsys):
    """1차 자료에서 이유가 하나만 남은 큰 까닭: 심판이 버린 자리를 아무도 채우지 않았다."""
    two = {pid: rec(pid, reasons=[(TEXT[pid], QUOTE[pid]), ("오래 두고 천천히 불리려는 뜻과 통합니다.", OTHER_QUOTE[pid])])
           for pid in TEXT}
    generated(env, capsys, lambda t, s, user: answer(two["P2"]) if shown_ids(user) == ["P2"] else answer(two["P3"], rec("P1")))

    def script(temperature, system, user):
        if system == JUDGE_SYSTEM_PROMPT:
            texts = [line for line in user.splitlines() if ". 이유: " in line]
            return {"verdicts": ["오래 두고" not in text for text in texts]}
        return filling(temperature, system, user)

    llm = Ollama(script)
    assert run("top-up", "--set", "train", llm=llm) == 0
    out = output(capsys)
    assert out["short_before"] == 3 and out["short_after"] == 0 and len(topups(llm)) == 2
    assert all("오래 두고" not in user for _, _, user in topups(llm))


def test_top_up_gives_up_after_the_given_rounds_and_does_not_start_over(env, capsys):
    generated(env, capsys)
    stubborn = Ollama()                                   # 채우라고 해도 같은 이유만 쓴다
    assert run("top-up", "--set", "train", "--rounds", "2", llm=stubborn) == 0
    out = output(capsys)
    assert out["asked"] == 4 and out["short_after"] == 3 and len(extras(env)) == 4
    again = Ollama()
    assert run("top-up", "--set", "train", "--rounds", "2", llm=again) == 0
    assert again.calls == [] and output(capsys)["asked"] == 0
    assert run("finalize", "--set", "train", "--judge", "--min-reasons", "2", llm=again) == 1
    report = output(capsys)
    assert report["dropped"] == {"이유 부족": 2} and report["kept"] == 0
    assert run("finalize", "--set", "train", "--judge", llm=again) == 0
    assert output(capsys)["kept"] == 2


def test_top_up_can_rescue_an_item_that_had_no_reason_at_all(env, capsys):
    generated(env, capsys, lambda t, s, user: answer(rec("P3")) if len(shown_ids(user)) == 2 else good(t, s, user))
    assert run("top-up", "--set", "train", llm=Ollama(filling)) == 0
    assert output(capsys)["short_after"] == 1             # P1은 한 바퀴에 하나씩 느는데 같은 이유를 되풀이한다
    assert run("finalize", "--set", "train", "--judge") == 0
    assert output(capsys)["kept"] == 2


def test_top_up_asks_the_judge_only_about_new_reasons(env, capsys):
    generated(env, capsys)
    llm = Ollama(filling)
    assert run("top-up", "--set", "train", llm=llm) == 0
    judged = [user for _, system, user in llm.calls if system == JUDGE_SYSTEM_PROMPT]
    assert len(judged) == 4
    assert all(TEXT["P3"] not in user and TEXT["P2"] not in user for user in judged[2:])
    done = Ollama(filling)
    assert run("finalize", "--set", "train", "--judge", "--min-reasons", "2", llm=done) == 0
    assert done.calls == []                               # 심판의 답은 이미 다 저장돼 있다


def test_top_up_format_errors_and_server_failures_do_not_stop_it(env, capsys):
    generated(env, capsys)

    def script(temperature, system, user):
        if system == TOPUP_SYSTEM_PROMPT and shown_ids(user) == ["P2"]:
            raise ConnectionError("끊김")
        return "깨진 답" if system == TOPUP_SYSTEM_PROMPT else good(temperature, system, user)

    assert run("top-up", "--set", "train", "--rounds", "1", llm=Ollama(script)) == 1
    out = output(capsys)
    assert out["failed"] == 1 and out["asked"] == 1 and out["format_errors"] == 1
    assert [row["item_id"] for row in extras(env)] == ["비밀id-1"]
    assert run("top-up", "--set", "train", "--rounds", "1", llm=Ollama(filling)) == 0
    assert [row["item_id"] for row in extras(env)] == ["비밀id-1", "비밀id-2"]


def test_top_up_does_not_ask_again_for_reasons_the_judge_could_not_look_at(env, capsys):
    generated(env, capsys)

    def script(temperature, system, user):
        if system == JUDGE_SYSTEM_PROMPT and "안전한 상품" in user:
            raise ConnectionError("끊김")
        return filling(temperature, system, user)

    llm = Ollama(script)
    assert run("top-up", "--set", "train", llm=llm) == 1   # 심판이 못 본 문항이 남았다
    out = output(capsys)
    assert [shown_ids(user) for _, _, user in topups(llm)] == [["P2"]]
    assert out["asked"] == 1 and out["failed"] >= 1 and out["not_judged"] == 1
    assert run("top-up", "--set", "train", llm=Ollama(filling)) == 0
    out = output(capsys)
    assert out["asked"] == 1 and out["not_judged"] == 0 and out["short_after"] == 0


@pytest.mark.parametrize("update", [{"exam": "다름"}, {"model": "다른모델"}, {"item_id": "모르는id"}])
@pytest.mark.parametrize("command", [("top-up",), ("finalize",)])
def test_extra_rows_made_from_other_inputs_are_refused(env, capsys, update, command):
    generated(env, capsys)
    assert run("top-up", "--set", "train", llm=Ollama(filling)) == 0
    path = env / "sft" / "train.extra.jsonl"
    first, *rest = extras(env)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in ({**first, **update}, *rest)),
                    encoding="utf-8", newline="\n")
    capsys.readouterr()
    assert run(*command, "--set", "train") == 1
    captured = capsys.readouterr()
    assert captured.out == "" and "train.extra.jsonl" in captured.err


def test_top_up_before_generate_is_an_error(env, capsys):
    assert run("top-up", "--set", "tune") == 1
    captured = capsys.readouterr()
    assert captured.out == "" and "generate" in captured.err


def test_audit_holds_the_answers_to_the_reported_minimum(env, capsys):
    for name in ("train", "tune"):
        generated(env, capsys, name=name)
        assert run("top-up", "--set", name, llm=Ollama(filling)) == 0
        assert run("finalize", "--set", name, "--judge", "--min-reasons", "2") == 0
    capsys.readouterr()
    assert run("audit") == 0
    assert output(capsys)["min_reasons"] == 2
    rewrite(env, with_answer(lambda recs: [recs[0].model_copy(update={"reasons": recs[0].reasons[:1]}), recs[1]]))
    assert failures(env, capsys)["train"] == {"이유 개수": 1}


@pytest.fixture
def ready(env, capsys):
    for name in ("train", "tune"):
        assert run("generate", "--set", name) == 0
        assert run("finalize", "--set", name) == 0
    capsys.readouterr()
    return env


def manifest(env) -> Path:
    return env / "sft" / "manifest.json"


def rewrite(env, change, name="train"):
    """완성된 파일의 첫 문항을 바꿔 쓰고, 다른 검사를 볼 수 있게 보고서의 해시도 맞춘다."""
    examples = finalized(env, name)
    examples[0] = change(examples[0])
    path = env / "sft" / f"{name}.sft.jsonl"
    path.write_text("".join(e.model_dump_json() + "\n" for e in examples), encoding="utf-8", newline="\n")
    change_report(env, name, sha256=build._sha256(path.read_bytes()))


def change_report(env, name, **update):
    path = env / "sft" / f"{name}.report.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**report, **update}), encoding="utf-8")


def failures(env, capsys, render=fake_render) -> dict:
    manifest(env).write_text("{}", encoding="utf-8")      # 지난번 표시가 남아 있다
    assert run("audit", render=render) == 1
    out = output(capsys)
    assert out["ok"] is False and not manifest(env).exists()
    return out["failures"]


def test_audit_passes_and_writes_the_manifest(ready, capsys):
    assert run("audit") == 0
    assert output(capsys) == {"ok": True, "n": {"train": 2, "tune": 1}, "judge": False, "min_reasons": 1, "failures": {}}
    written = json.loads(manifest(ready).read_text(encoding="utf-8"))
    assert written["judge"] is False
    files = written["files"]
    assert set(files) == {"train.sft.jsonl", "tune.sft.jsonl"}
    assert files["train.sft.jsonl"]["n"] == 2 and files["tune.sft.jsonl"]["n"] == 1
    for name, entry in files.items():
        assert entry["sha256"] == build._sha256((ready / "sft" / name).read_bytes()) and len(entry["sha256"]) == 64


def with_answer(change):
    def apply(example):
        recommendations = picks(example)
        return example.model_copy(update={"answer": format_answer(change(recommendations))})
    return apply


def with_reason(**update):
    def change(recommendations):
        first = recommendations[0]
        return [first.model_copy(update={"reasons": [first.reasons[0].model_copy(update=update)]}),
                *recommendations[1:]]
    return with_answer(change)


@pytest.mark.parametrize("change,name", [
    (with_answer(lambda recs: recs[:1]), "정답 상품과 다름"),
    (with_answer(lambda recs: recs[::-1]), "정답 상품과 다름"),
    (lambda e: e.model_copy(update={"answer": e.answer[:-1]}), "답 형식"),
    (lambda e: e.model_copy(update={"answer": json.dumps(json.loads(e.answer))}), "답 모양"),
    (with_reason(text=QUOTE["P3"] + " 좋습니다."), "이유 규칙"),
    (with_reason(quote="하루만 맡겨도  이자가 쌓이는 구조를 가지고"), "원문과 다른 인용"),
    (with_answer(lambda recs: [recs[0].model_copy(update={"reasons": [
        Reason(text=t, quote=QUOTE["P3"]) for t in (TEXT["P3"], *MORE)]}), recs[1]]), "이유 개수"),
    (with_answer(lambda recs: [recs[0].model_copy(update={"reasons": [
        Reason(text=t, quote=QUOTE["P3"]) for t in (TEXT["P3"], MORE[0])]}), recs[1]]), "같은 인용"),
    (lambda e: e.model_copy(update={"prompt": e.prompt.replace("안전한", "안전 한")}), "프롬프트"),
    (lambda e: e.model_copy(update={"prompt": e.prompt.replace("- 상품 ID: P2", "- 상품 ID: X-BAD")}), "부적합 상품"),
    (lambda e: e.model_copy(update={"item_id": "비밀id-모름"}), "문제 파일에 없는 문항"),
    (lambda e: e.model_copy(update={"item_id": "비밀id-2"}), "겹친 문항"),
    (lambda e: e.model_copy(update={"item_id": "비밀id-4"}), "개발용과 겹침")])
def test_audit_catches_a_broken_example(ready, capsys, change, name):
    rewrite(ready, change)
    assert failures(ready, capsys)["train"][name] == 1


def test_audit_catches_a_one_character_render_difference(ready, capsys):
    found = failures(ready, capsys, lambda llm, s, u: render_prompt(s, u).replace("\n\n</think>", "\n</think>"))
    assert found == {"train": {"Ollama 글과 다름": 2}, "tune": {"Ollama 글과 다름": 1}}


def remake(env, name, items):
    """문제 파일이 처음부터 잘못된 경우: 그 파일로 자료를 다시 만든다."""
    save_items(env / f"{name}.jsonl", items)
    write_conditions(env, name, items)
    (env / "sft" / f"{name}.raw.jsonl").unlink()
    assert run("generate", "--set", name) == 0
    assert run("finalize", "--set", name) == 0


@pytest.mark.parametrize("name,question,found", [
    ("train", "개발용  비밀 질문", {"train": {"개발용과 겹침": 1}}),
    ("tune", "검증용 비밀질 문", {"tune": {"검증 폴더와 겹침": 1}}),
    ("tune", "안전한상품 알려줘", {"tune": {"학습용과 겹침": 1}})])
def test_audit_catches_leaked_questions_whatever_the_spacing(ready, capsys, name, question, found):
    remake(ready, name, [item("비밀id-새것", question=question)])
    capsys.readouterr()
    assert failures(ready, capsys) == found


def test_audit_uses_question_hashes_where_the_validation_folder_is_missing(ready, capsys, monkeypatch):
    monkeypatch.setattr(build, "load_labels", lambda d, split: [])
    (ready / "validation.sha256").write_text(build.question_hash("검증용 비밀질문") + "\n", encoding="ascii")
    assert run("audit") == 0
    remake(ready, "tune", [item("비밀id-새것", question="검증용 비밀질 문")])
    capsys.readouterr()
    assert failures(ready, capsys) == {"tune": {"검증 폴더와 겹침": 1}}


def test_audit_catches_unreadable_and_empty_files(ready, capsys):
    path = ready / "sft" / "train.sft.jsonl"
    whole = path.read_bytes()
    path.write_bytes(whole[:-20])
    assert failures(ready, capsys)["train"]["읽을 수 없는 줄"] == 1
    assert path.read_bytes() == whole[:-20]               # 점검은 자료를 고치지 않는다
    path.write_bytes(b"")
    assert failures(ready, capsys)["train"]["완성되지 않음"] == 1


def test_audit_catches_a_file_cut_at_a_line_end(ready, capsys):
    path = ready / "sft" / "train.sft.jsonl"
    path.write_bytes(path.read_bytes().split(b"\n")[0] + b"\n")
    assert failures(ready, capsys) == {"train": {"보고서와 다름": 1}}


@pytest.mark.parametrize("update", [{"sha256": "0" * 64}, {"lines": 3}, {"kept": 3}])
def test_audit_compares_the_file_with_its_report(ready, capsys, update):
    change_report(ready, "train", **update)
    assert failures(ready, capsys) == {"train": {"보고서와 다름": 1}}


def test_audit_refuses_when_only_one_set_was_judged(ready, capsys):
    assert run("finalize", "--set", "tune", "--judge") == 0
    capsys.readouterr()
    assert failures(ready, capsys) == {name: {"심판 여부가 서로 다름": 1} for name in ("train", "tune")}
    assert run("finalize", "--set", "train", "--judge") == 0
    capsys.readouterr()
    assert run("audit") == 0
    assert output(capsys)["judge"] is True
    assert json.loads(manifest(ready).read_text(encoding="utf-8"))["judge"] is True


def test_audit_refuses_too_few_items(ready, capsys, monkeypatch):
    monkeypatch.setattr(build, "MIN_TUNE", 2)
    assert failures(ready, capsys) == {"tune": {"완성되지 않음": 1}}


def test_audit_refuses_data_that_finalize_stopped(ready, capsys):
    path = ready / "sft" / "tune.report.json"
    change_report(ready, "tune", stop=True)
    assert failures(ready, capsys) == {"tune": {"완성되지 않음": 1}}
    path.unlink()
    assert failures(ready, capsys) == {"tune": {"완성되지 않음": 1}}


def test_audit_catches_a_reason_repeated_across_products(ready, capsys):
    def repeat(recommendations):
        first, second = recommendations
        same = second.reasons[0].model_copy(update={"text": first.reasons[0].text})
        return [first, second.model_copy(update={"reasons": [same]})]

    rewrite(ready, with_answer(repeat))
    assert failures(ready, capsys) == {"train": {"이유 규칙": 1}}


def test_finalize_that_died_midway_does_not_look_finished(ready, capsys, monkeypatch):
    write = build._write

    def dies(path, text):
        if path.name.endswith(".report.json"):
            raise KeyboardInterrupt
        write(path, text)

    (ready / "sft" / "review10.md").unlink()
    with monkeypatch.context() as patch:
        patch.setattr(build, "_write", dies)
        with pytest.raises(KeyboardInterrupt):
            run("finalize", "--set", "train")
    assert (ready / "sft" / "review10.md").exists()       # 보고서가 맨 마지막이다
    assert not (ready / "sft" / "build.lock").exists()
    assert failures(ready, capsys) == {"train": {"완성되지 않음": 1}}


def test_audit_refuses_when_there_is_nothing_to_compare_with(ready, capsys, monkeypatch):
    monkeypatch.setattr(build, "load_labels", lambda d, split: [])
    assert run("audit") == 1
    captured = capsys.readouterr()
    assert captured.out == "" and "검증 폴더" in captured.err and not manifest(ready).exists()


@pytest.mark.parametrize("error", [ConnectionError, httpx.ReadError])
def test_audit_without_the_files_or_the_server_leaves_no_manifest(ready, capsys, error):
    def down(llm, system, user):
        raise error("Ollama가 꺼져 있습니다")

    manifest(ready).write_text("{}", encoding="utf-8")
    assert run("audit", render=down) == 1
    captured = capsys.readouterr()
    assert captured.out == "" and "꺼져" in captured.err and not manifest(ready).exists()
    (ready / "sft" / "tune.sft.jsonl").unlink()
    assert run("audit") == 1
    assert "tune.sft.jsonl" in capsys.readouterr().err


def test_ollama_render_asks_only_for_the_rendered_text():
    sent = []

    class Client:
        def _request_raw(self, *args, **kwargs):
            sent.append((args, kwargs))
            return SimpleNamespace(json=lambda: {"_debug_info": {"rendered_template": "글"}})

    llm = SimpleNamespace(model="base", temperature=0.0, client=Client())
    assert build.ollama_render(llm, "지시", "질문") == "글"
    (args, kwargs), = sent
    assert args == ("POST", "/api/chat")
    assert kwargs["json"] == {
        "model": "base", "stream": False, "think": False, "_debug_render_only": True,
        "messages": [{"role": "system", "content": "지시"}, {"role": "user", "content": "질문"}],
        "options": {"temperature": 0.0, "num_ctx": NUM_CTX, "num_predict": NUM_PREDICT}}


@pytest.mark.parametrize("body", [{"message": {}}, {"_debug_info": None}, {"_debug_info": {}}])
def test_ollama_render_without_debug_info_is_a_clear_error(body):
    client = SimpleNamespace(_request_raw=lambda *a, **k: SimpleNamespace(json=lambda: body))
    with pytest.raises(build.ScoreError, match="_debug_render_only"):
        build.ollama_render(SimpleNamespace(model="base", temperature=0.0, client=client), "지시", "질문")


def test_unknown_arguments_are_refused(env):
    for argv in (["generate", "--set", "dev"], ["generate", "--set", "train", "--limit", "0"],
                 ["generate", "--set", "train", "--workers", "0"], ["finalize", "--set", "train", "--workers", "9"], []):
        with pytest.raises(SystemExit):
            run(*argv)


# ---- 상품 순서를 섞은 자료 ----

def make_shuffled(env, capsys, name="shuffled") -> Path:
    assert run("audit") == 0
    out = env.parent / name
    assert shuffle.main(["--out", str(out)]) == 0
    capsys.readouterr()
    return out


def test_shuffled_data_is_the_original_plus_one_reordered_copy_of_each(ready, capsys):
    out = make_shuffled(ready, capsys)
    before = finalized(ready)
    after = [SftExample(**row) for row in rows(out / "train.sft.jsonl")]
    assert after[:len(before)] == before and len(after) == 2 * len(before)
    for original, copy in zip(before, after[len(before):], strict=True):
        assert copy.item_id == original.item_id + "#2"
        assert sorted(shown_ids(copy.prompt)) == sorted(shown_ids(original.prompt))
        assert shown_ids(copy.prompt) != shown_ids(original.prompt)
        assert "X-BAD" not in copy.prompt
        order = shown_ids(copy.prompt)
        picked = [r.product_id for r in picks(copy)]
        assert picked == sorted(picked, key=order.index)       # 답은 새 순서를 따른다
        assert {r.product_id: r.reasons for r in picks(copy)} == {r.product_id: r.reasons for r in picks(original)}


def test_shuffled_files_are_repeatable_and_ready_for_training(ready, capsys):
    out, again = make_shuffled(ready, capsys), make_shuffled(ready, capsys, "again")
    for name in ("train.sft.jsonl", "tune.sft.jsonl", "manifest.json"):
        assert (out / name).read_bytes() == (again / name).read_bytes()
    assert (out / "tune.sft.jsonl").read_bytes() == (ready / "sft" / "tune.sft.jsonl").read_bytes()
    files = json.loads((out / "manifest.json").read_text(encoding="utf-8"))["files"]
    assert files["train.sft.jsonl"] == {"sha256": build._sha256((out / "train.sft.jsonl").read_bytes()), "n": 4}
    assert files["tune.sft.jsonl"]["n"] == 1


def test_shuffle_refuses_data_that_is_not_what_was_audited(ready, capsys):
    assert run("audit") == 0
    path = ready / "sft" / "train.sft.jsonl"
    path.write_bytes(path.read_bytes() + b"\n")
    capsys.readouterr()
    out = ready.parent / "shuffled"
    assert shuffle.main(["--out", str(out)]) == 1
    captured = capsys.readouterr()
    assert captured.out == "" and "manifest.json" in captured.err and not out.exists()
