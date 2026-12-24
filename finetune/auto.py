"""학습, 변환, 채점, 다음 학습을 사람 없이 잇는다(규칙: docs/specs/2026-12-24-auto-training.md).

  python auto.py tick         상태를 보고 할 일 하나를 한다. server/auto.sh가 1분마다 부른다
  python auto.py report       아무것도 바꾸지 않고 지금 상태와 기록을 보여 준다
  python auto.py judge 모델   비교용 286문제에서 Qwen 2차와 견준다. tick이 부른다

순서는 늘 같다: 파일에서 상태를 읽고(read_state), 새로 일어난 일을 적고(notes), 할 일 하나를 정해(decide), 한다(act).
notes와 decide는 받은 값만 본다. 그래서 서버 없이 모든 경우를 테스트할 수 있고, 도중에 죽어도 다음 tick이 파일을 보고 이어 간다.
기록에는 이름, 설정값, 개수, 점수만 적는다. 문제나 상품의 글은 읽지도 적지도 않는다.
"""
import argparse
import contextlib
import hashlib
import json
import math
import os
import random
import signal
import subprocess
import sys
import time as system_time
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta, timezone
from pathlib import Path

try:
    from finetune.train import CHECKPOINT_MARKER, complete_checkpoints, read_evals, read_json, write_json
except ModuleNotFoundError:   # python finetune/auto.py로 부르면 finetune 폴더에서 찾는다
    from train import CHECKPOINT_MARKER, complete_checkpoints, read_evals, read_json, write_json

# ---- 바꿀 수 있는 값. 때는 모두 한국 시각이다(서버의 시계는 UTC)

KST = timezone(timedelta(hours=9))
DEADLINE = datetime(2026, 12, 26, 15, 0, tzinfo=KST).timestamp()   # 이때까지만 학습한다
LAST_START, NIGHT, MORNING = time(21, 10), time(21, 40), time(8, 0)   # 학습을 더 켜지 않는 때, 모두 끄는 때, 다시 켜도 되는 때
CLOSED_DAYS = (5, 6)   # 서버가 열리지 않는 토요일과 일요일

# 학습 목록: 이름과 학습률(FT_LR). 첫 줄이 본 학습이고 나머지는 비교 학습이다. 학습을 더하려면 한 줄을 더한다
RUNS = (
    ("gemma1", "5e-5"),
    ("gemma-lr1e4", "1e-4"),
    ("gemma-lr25e6", "2.5e-5"),
)
ZERO_MODEL = "ft-zero-g12"   # 배우기 전 Gemma. 견줄 값으로 한 번 채점한다
KEEP = "Qwen 2차"            # 기준을 넘은 모델이 없으면 그대로 쓰는 것

# 본 학습을 켤 때 쓴 것과 똑같아야 저장본에서 이어 돌 수 있다(train.py의 make_identity)
LIMIT = 300        # 상품 설명을 앞에서부터 보여 주는 글자 수
DATA, BASE, MIN_FREE_GB = f"data/pick-{LIMIT}", "models/gemma-4-12B-it", 27
TRAIN_ENV = {"FT_FAMILY": "gemma", "FT_MAX_EPOCHS": "1", "FT_SAVES": "12", "CUDA_VISIBLE_DEVICES": "0"}

TRIAL_STEP = 180                                                 # 비교 학습을 멈추고 견주는 스텝(step)
COLLAPSE_LOSS, COLLAPSE_WINDOW, COLLAPSE_AFTER = 0.40, 30, 120   # 무너짐: 120스텝 뒤에 30스텝 평균 손실(loss)이 0.40을 넘음
TIME_MARGIN, START_HOURS, UNKNOWN_HOURS = 1.2, 0.6, 9.0          # 걸릴 시간: 잰 값의 1.2배, 불러오기와 마무리, 잰 것이 없을 때
MAX_FAILS = 5
RETRY_WAIT = 300   # 실패한 뒤 다시 켜기까지, 멈추라는 신호를 다시 보내기까지 기다리는 초
MIN_HOURS = 0.3    # run.sh가 이보다 적게 남으면 켜지 않는다

QUIT = 10          # tick의 종료 코드: 모두 끝났거나 밤이라 auto.sh도 멈춘다

NIGHT_TEXT = "밤이라 저장하고 멈춤"
WORKS = {"convert": "변환", "dev": "개발용 200문제 채점", "compare": "비교용 286문제 채점", "judge": "Qwen 2차와 견주기"}
OPENED = ("start", "adopt")
CLOSED = ("stop", "night", "done", "fail", "memory", "power")


@dataclass
class Run:
    """학습 하나의 폴더에서 읽은 것."""
    name: str
    lr: str
    alive: bool = False
    losses: list[float] = field(default_factory=list)    # 스텝마다의 학습 손실
    evals: dict[int, dict] = field(default_factory=dict)  # 스텝 → 검증 손실(loss, id_loss)
    saved: int = 0               # 마지막 온전한 저장본(checkpoint)의 스텝
    total: int = 0               # 정한 스텝 수. 아직 모르면 0
    hours: float = 0.0           # 학습과 검증에 든 시간
    aborted: bool = False        # train.py가 이상하다고 보고 스스로 멈췄다
    no_memory: bool = False      # GPU 메모리가 모자라 사전 시험(preflight)에서 떨어졌다
    final: dict | None = None    # 끝까지 돈 뒤의 final/summary.json

    @property
    def step(self) -> int:
        return len(self.losses)


@dataclass
class State:
    now: float
    boot: str                    # 서버가 켜질 때마다 달라지는 값
    runs: list[Run]
    events: list[dict] = field(default_factory=list)
    results: dict[str, dict] = field(default_factory=dict)   # 끝난 변환과 채점: "dev ft-gemma1-12b" → 점수
    rows: dict[str, int] = field(default_factory=dict)       # 채점하다 만 문항 수
    paused: bool = False
    working: bool = False        # 변환이나 채점이 도는 중


@dataclass
class Action:
    kind: str    # wait, start, stop, night, collect, work, sleep, finish, done
    name: str
    text: str    # 상태 한 줄
    detail: dict = field(default_factory=dict)


def stamp(now: float) -> str:
    return datetime.fromtimestamp(now, KST).isoformat(timespec="seconds")


def when(event: dict) -> float:
    return datetime.fromisoformat(event["time"]).timestamp()


def at_night(now: float, since: time) -> bool:
    """since부터 다음 날 아침까지의 사이인지."""
    clock = datetime.fromtimestamp(now, KST).time()
    return clock >= since or clock < MORNING


def open_hours(now: float) -> float:
    """기한까지 서버가 열려 있을 시간. 밤과 주말은 빼고, 지금 켜져 있으면 오늘은 주말이어도 넣는다."""
    today, hours = datetime.fromtimestamp(now, KST).date(), 0.0
    for days in range((datetime.fromtimestamp(DEADLINE, KST).date() - today).days + 1):
        day = today + timedelta(days=days)
        opens, closes = (datetime.combine(day, clock, KST).timestamp() for clock in (MORNING, NIGHT))
        if days == 0 or day.weekday() not in CLOSED_DAYS:
            hours += max(0.0, min(closes, DEADLINE) - max(opens, now)) / 3600
    return hours


def model_of(name: str) -> str:
    return f"ft-{name}-12b"


def is_work(name: str) -> bool:
    """변환이나 채점의 이름("dev ft-gemma1-12b")인지. 아니면 학습의 이름이다."""
    return name.split(" ")[0] in WORKS


def title(name: str) -> str:
    kind, _, model = name.partition(" ")
    return f"{model} {WORKS[kind]}" if is_work(name) else name


# ---- 적어 둔 일에서 읽는 것


def last_life(state: State, name: str) -> dict | None:
    """이 학습이나 작업을 마지막으로 켜거나 끝낸 일."""
    return next((e for e in reversed(state.events) if e["name"] == name and e["event"] in OPENED + CLOSED), None)


def waiting(state: State, name: str, kinds: tuple[str, ...]) -> bool:
    """마지막 일이 kinds 가운데 하나이고 아직 5분이 지나지 않았는지."""
    last = last_life(state, name)
    return last is not None and last["event"] in kinds and state.now - when(last) < RETRY_WAIT


def gave_up(state: State, name: str, place: int) -> bool:
    """같은 자리에서 다섯 번 실패했는지. 사람이 쉬었다 다시 켜면 처음부터 센다."""
    since = max((i for i, e in enumerate(state.events) if e["event"] == "resume"), default=0)
    fails = [e for e in state.events[since:] if e["event"] == "fail" and e["name"] == name and e["step"] == place]
    return len(fails) >= MAX_FAILS


def going_to_end(state: State, run: Run) -> bool:
    return run is state.runs[0] or any(e["name"] == run.name and e.get("goal") == "end" for e in state.events)


# ---- 학습


def recent_loss(run: Run, step: int) -> float:
    """step까지 30스텝의 평균 손실."""
    window = run.losses[max(0, step - COLLAPSE_WINDOW):step]
    return sum(window) / max(1, len(window))


def collapse_step(run: Run) -> int | None:
    """무너진 스텝. 넘은 적이 있으면 그 뒤에 돌아와도 무너진 것이다."""
    return next((step for step in range(COLLAPSE_AFTER + 1, run.step + 1) if recent_loss(run, step) > COLLAPSE_LOSS), None)


def collapsed(state: State, run: Run) -> bool:
    return (run.aborted or collapse_step(run) is not None
            or any(e["event"] == "collapse" and e["name"] == run.name for e in state.events))


def id_loss(run: Run) -> float | None:
    """180스텝의 상품 번호 손실."""
    value = run.evals.get(TRIAL_STEP, {}).get("id_loss")
    return value if value is not None and math.isfinite(value) else None


def hours_needed(state: State, run: Run) -> float:
    """남은 스텝을 모두 도는 데 필요한 시간. 본 학습이 한 스텝에 쓴 시간으로 셈한다."""
    main = state.runs[0]
    whole = main.hours / main.step * main.total * TIME_MARGIN if main.step else UNKNOWN_HOURS
    return whole * (1 - run.saved / run.total if run.total else 1) + START_HOURS


def time_is_up(state: State) -> bool:
    return (DEADLINE - state.now) / 3600 < MIN_HOURS


def outcome(state: State, run: Run, goal: str) -> tuple[str, str] | None:
    """더 돌리지 않을 학습이면 (무슨 일, 까닭), 아직 돌려야 하면 None. goal은 trial(180스텝까지)이나 end(끝까지)."""
    main = state.runs[0]
    if collapsed(state, run):
        return "collapse", "무너짐"
    if goal == "end" and run.final:
        return "done", "끝까지 돌았다"
    if run.total and main.total and run.total != main.total:
        return "drop", f"정한 스텝 수가 {run.total}이라 본 학습({main.total})과 견줄 수 없다"
    if goal == "trial" and TRIAL_STEP in run.evals:
        return "reached", f"{TRIAL_STEP}스텝의 검증 손실이 적혔다"
    if run.alive:
        return None
    if gave_up(state, run.name, run.saved):
        return "drop", f"같은 자리({run.saved}스텝)에서 {MAX_FAILS}번 실패했다"
    if goal == "trial":
        broken = next((r for r in state.runs if collapsed(state, r) and float(r.lr) < float(run.lr)), None)
        if broken:
            return "skip", f"학습률이 더 작은 학습이 무너졌다: {broken.name}({broken.lr})"
    if going_to_end(state, run):   # 이미 끝까지 돌리던 것은 다 못 돌아도 그때까지의 저장본을 쓴다
        return ("skip", "기한까지 남은 시간이 없고 저장본도 없다") if time_is_up(state) and not run.saved else None
    hours, needed = open_hours(state.now), hours_needed(state, run)
    if hours < needed:
        return "skip", f"기한까지 서버가 열려 있을 시간은 {hours:.1f}시간인데 끝까지 도는 데 {needed:.1f}시간이 필요하다"
    return None


def winner(state: State) -> tuple[bool, Run | None]:
    """(정할 때가 되었나, 끝까지 이어 학습할 비교 학습)."""
    main, *trials = state.runs
    if outcome(state, main, "end") is None or any(outcome(state, t, "trial") is None for t in trials):
        return False, None
    able = [t for t in trials if id_loss(t) is not None
            and (outcome(state, t, "end") or ("",))[0] not in ("collapse", "drop")]
    best = min(able, key=id_loss, default=None)
    if best and has_model(state, main) and not (id_loss(main) is not None and id_loss(best) < id_loss(main)):
        return True, None
    return True, best


def has_model(state: State, run: Run) -> bool:
    return run.final is not None and not collapsed(state, run)


# ---- 변환과 채점


def dev_f1(state: State, model: str) -> float | None:
    return state.results.get(f"dev {model}", {}).get("f1")


def next_work(state: State, run: Run | None) -> str | None:
    """이 모델에 남은 첫 일. run이 없으면 배우기 전 Gemma다. 앞의 일을 못 했으면 뒤의 일도 하지 않는다."""
    if run is None:
        steps = [(f"dev {ZERO_MODEL}", None), (f"compare {ZERO_MODEL}", None)]
    elif has_model(state, run):
        model = model_of(run.name)
        convert, dev, compare = f"convert {model}", f"dev {model}", f"compare {model}"
        steps = [(convert, None), (dev, convert), (compare, convert), (f"judge {model}", compare)]
        rivals = [f1 for r in state.runs if r is not run and (f1 := dev_f1(state, model_of(r.name))) is not None]
        if run is not state.runs[0] and not (dev_f1(state, model) or 0) > max(rivals, default=-1):
            steps = steps[:2]   # 비교용 286문제는 개발용 200문제에서 이긴 모델만 푼다
    else:
        return None
    return next((name for name, before in steps if name not in state.results
                 and (before is None or before in state.results)
                 and not gave_up(state, name, state.rows.get(name, 0))), None)


def final_model(state: State) -> str:
    """쓸 모델. 후보는 개발용 200문제 F1이 높은 쪽(같으면 먼저 적힌 쪽)이고, 못 넘으면 다음 것을 본다."""
    judged = [m for m in (model_of(r.name) for r in state.runs) if f"judge {m}" in state.results]
    judged.sort(key=lambda m: -(dev_f1(state, m) or 0))
    return next((m for m in judged if state.results[f"judge {m}"]["passed"]), KEEP)


# ---- 할 일 하나


def decide(state: State) -> Action:
    main, *trials = state.runs
    night = at_night(state.now, NIGHT)
    for run in state.runs:
        if not run.alive:
            continue
        ended = outcome(state, run, "end" if going_to_end(state, run) else "trial")
        why = NIGHT_TEXT if night else "쉬기" if state.paused else ended[1] if ended and ended[0] != "done" else None
        if why is None:
            return Action("wait", run.name, f"{run.name} 학습 중 ({run.step}/{run.total or '?'}스텝)")
        if waiting(state, run.name, ("stop", "night")):
            return Action("wait", run.name, f"{run.name} 저장하고 멈추는 중")
        return Action("night" if night else "stop", run.name, f"{run.name}에 멈추라는 신호를 보냄: {why}", {"step": run.step, "why": why})
    if state.working:
        name = next((e["name"] for e in reversed(state.events) if e["event"] == "start" and is_work(e["name"])), f"convert {model_of(main.name)}")
        if night and not waiting(state, name, ("night",)):
            return Action("night", name, f"{title(name)}에 멈추라는 신호를 보냄: 밤", {"why": "밤이라 멈춤. 끊긴 데서 다시 한다"})
        return Action("wait", name, f"{title(name)} 중")
    if night:
        return Action("sleep", "", f"밤이라 쉬는 중 ({MORNING:%H:%M}부터 이어 돈다)")
    if state.paused:
        return Action("wait", "", "쉬는 중. logs/auto/pause를 지우면 이어 돈다")

    def train(run: Run, goal: str) -> Action | None:
        if outcome(state, run, goal):
            return None
        if waiting(state, run.name, ("fail", "memory")):
            return Action("wait", run.name, f"{run.name} 다시 켜기를 기다리는 중 (5분)")
        if goal == "end" and time_is_up(state):
            return Action("collect", run.name, f"{run.name} 기한이 다 되어 있는 저장본을 모음", {"step": run.saved})
        if at_night(state.now, LAST_START):
            return Action("wait", run.name, f"곧 밤이라 학습을 켜지 않음. 다음 할 일: {run.name}")
        return Action("start", run.name, f"{run.name} 학습을 켬 ({run.saved}스텝부터)", {"goal": goal, "step": run.saved})

    def work(run: Run | None) -> Action | None:
        name = next_work(state, run)
        if name and waiting(state, name, ("fail",)):
            return Action("wait", name, f"{title(name)} 다시 하기를 기다리는 중 (5분)")
        return Action("work", name, f"{title(name)} 시작") if name else None

    found = train(main, "end") or work(main) or work(None)
    for trial in trials:
        found = found or train(trial, "trial")
    best = winner(state)[1]
    if best:
        found = found or train(best, "end") or work(best)
    if found:
        return found
    model = final_model(state)
    end = next((e for e in reversed(state.events) if e["event"] == "finish"), None)
    if end and end["name"] == model:
        return Action("done", model, f"모두 끝. 쓸 모델: {model}")
    return Action("finish", model, f"모두 끝. 쓸 모델: {model}", {"why": final_reason(state)})


def final_reason(state: State) -> str:
    parts = []
    for run in state.runs:
        got = state.results.get(f"judge {model_of(run.name)}")
        if got:
            parts.append(f"{run.name}: {KEEP}보다 {got['diff']:+.4f}(95% 구간 {got['low']:+.4f}~{got['high']:+.4f}), "
                         f"형식 오류 {got['format_error']}, {'합격' if got['passed'] else '불합격'}")
        elif has_model(state, run):
            parts.append(f"{run.name}: 비교용 286문제를 재지 않음")
    return ". ".join(parts) or "끝까지 학습한 모델이 없다"


# ---- 새로 일어난 일


def notes(state: State) -> list[dict]:
    """아직 적지 않은 일. 적고 나서 다시 부르면 빈 목록이다."""
    found: list[dict] = []

    def note(event: str, name: str, **numbers) -> None:
        found.append({"event": event, "name": name, **numbers})

    def once(event: str, name: str, **numbers) -> None:
        if not any((e["event"], e["name"]) == (event, name) for e in state.events):
            note(event, name, **numbers)

    turned = next((e["event"] for e in reversed(state.events) if e["event"] in ("pause", "resume")), "resume")
    if state.paused != (turned == "pause"):
        note("pause" if state.paused else "resume", "")

    for run in state.runs:
        seen = {e["step"] for e in state.events if e["event"] == "eval" and e["name"] == run.name}
        for step, value in sorted(run.evals.items()):
            if step not in seen:
                note("eval", run.name, step=step, loss=value["loss"], id_loss=value["id_loss"])
        last = last_life(state, run.name)
        opened = last is not None and last["event"] in OPENED
        if collapsed(state, run):
            step = collapse_step(run) or run.step
            once("collapse", run.name, step=step, loss=round(recent_loss(run, step), 4))
        elif run.alive:
            if not opened and (last is None or last["event"] not in ("stop", "night")):   # 이 둘은 아직 저장하는 중이다
                note("adopt", run.name, step=run.step, boot=state.boot)
        elif run.final:
            once("done", run.name, step=run.final["last_step"], best_step=run.final["best_step"], hours=round(run.hours, 2))
        elif opened and last.get("boot") != state.boot:
            note("power", run.name, step=run.saved)
        elif opened:
            note("memory" if run.no_memory else "fail", run.name, step=run.saved)

    names = {e["name"] for e in state.events if is_work(e["name"])} | set(state.results)
    for name in sorted(names):
        last = last_life(state, name)
        if name in state.results:
            once("done", name, **state.results[name])
        elif last and last["event"] in OPENED and not state.working:
            place = state.rows.get(name, 0)
            note("fail" if last.get("boot") == state.boot else "power", name, step=place)
        if name not in state.results and gave_up(state, name, state.rows.get(name, 0)):
            once("drop", name, why=f"같은 자리에서 {MAX_FAILS}번 실패했다")

    main, *trials = state.runs
    decided, best = winner(state)
    ends = [(main, "end")]
    if outcome(state, main, "end"):   # 비교 학습은 본 학습이 끝나야 차례가 온다
        ends += [(t, "trial") for t in trials] + [(t, "end") for t in trials if t is best or going_to_end(state, t)]
    for run, goal in ends:
        ended = outcome(state, run, goal)
        if ended and ended[0] == "reached":
            once("reached", run.name, step=TRIAL_STEP, id_loss=round(run.evals[TRIAL_STEP]["id_loss"], 4))
        elif ended and ended[0] in ("drop", "skip"):
            once(ended[0], run.name, why=ended[1])
    if decided:
        losses = ", ".join(f"{r.name} {id_loss(r):.4f}" for r in state.runs if id_loss(r) is not None)
        why = (f"{TRIAL_STEP}스텝의 상품 번호 손실: {losses or '없음'}. "
               + (f"끝까지 이어 학습할 것: {best.name}" if best else "더 이어 학습할 것이 없다"))
        if next((e["why"] for e in reversed(state.events) if e["event"] == "choose"), None) != why:
            note("choose", best.name if best else main.name, why=why)
    return found


# ---- 파일과 프로세스


def take_lock(path: Path):
    """잠근 파일. 다른 프로그램이 잡고 있으면 None. 잡은 프로그램이 죽으면 저절로 풀린다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    file = path.open("a")
    try:
        if os.name == "posix":
            import fcntl
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        else:   # 테스트를 돌리는 윈도우
            import msvcrt
            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        file.close()
        return None
    return file


def append_event(path: Path, event: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab+") as file:
        if file.tell():
            file.seek(-1, os.SEEK_END)
            if file.read(1) != b"\n":   # 지난번에 쓰다가 꺼졌다. 이어 쓰면 이번 줄까지 못 읽는다
                file.write(b"\n")
        file.write((json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8"))


class Server:
    """서버의 파일 자리와, 프로세스와 GPU를 만지는 일. 테스트는 프로세스 부분만 갈아 끼운다."""

    proc = Path("/proc")
    ollama = "http://127.0.0.1:11434"
    sleep = staticmethod(system_time.sleep)

    def __init__(self, root: Path):
        self.root, self.logs, self.auto = root, root / "logs", root / "logs" / "auto"
        self.work_lock = self.logs / "g2.lock"   # 전에 쓰던 g2.sh와 같은 잠금이라 둘이 같이 돌 수 없다
        code = root / "repo9" / "finetune"       # 본 학습을 켠 코드. 이어 돌 때도 같은 코드를 쓴다
        self.run_command = ["bash", str(code / "server" / "run.sh")]
        self.collect_command = [sys.executable, str(code / "train.py")]
        self.work_command = ["bash", str(Path(__file__).resolve().parent / "server" / "work.sh")]

    def out(self, name: str) -> Path:
        return self.root / "out" / name

    def now(self) -> float:
        return system_time.time()

    def boot(self) -> str:
        """컨테이너만 새로 켜져도 달라지게 1번 프로세스가 켜진 때도 넣는다."""
        started = (self.proc / "1" / "stat").read_text(errors="replace").rpartition(")")[2].split()[19]
        return hashlib.sha256(((self.proc / "sys/kernel/random/boot_id").read_text() + started).encode()).hexdigest()[:8]

    # ---- 프로세스 찾기. 번호를 적은 파일은 서버가 다시 켜지면 남의 번호가 될 수 있어, 명령 줄을 직접 본다

    def processes(self):
        """(번호, 묶음 번호, 명령 줄)."""
        for folder in self.proc.iterdir():
            if folder.name.isdigit():
                try:
                    args = (folder / "cmdline").read_bytes().decode("utf-8", "replace").split("\0")
                    group = int((folder / "stat").read_text(errors="replace").rpartition(")")[2].split()[2])
                except OSError:   # 읽는 사이에 끝났다
                    continue
                yield int(folder.name), group, args

    def groups(self, name: str) -> set[int]:
        """이 학습을 돌리는 프로세스 묶음. run.sh만 죽고 train.py가 남아 있어도 찾는다. 다른 폴더의 같은 이름은 우리 것이 아니다."""
        out = self.out(name).as_posix()
        return {group for _, group, args in self.processes()
                if any(a.endswith(("/run.sh", "/train.py")) for a in args) and out in args}

    def work_groups(self) -> set[int]:
        ours = self.root.as_posix() + "/"
        return {group for _, group, args in self.processes() if any(a.startswith(ours) and a.endswith("/work.sh") for a in args)
                or len(args) > 2 and args[1].startswith(ours) and args[1].endswith("/auto.py") and args[2] == "judge"}

    def ollama_groups(self) -> set[int]:
        return {group for _, group, args in self.processes() if args[:2] == [str(self.root / "ollama/bin/ollama"), "serve"]}

    def working(self) -> bool:
        """변환이나 채점이 도는지. 도는 동안 그 프로그램과 거기서 켠 프로그램들이 잠금을 쥐고 있다."""
        lock = take_lock(self.work_lock)
        if lock:
            lock.close()
        return lock is None

    # ---- 켜고 끄기

    def train_arguments(self, run: Run) -> list[str]:
        return [str(self.root / DATA), str(self.root / BASE), str(self.out(run.name))]

    def start_training(self, run: Run, now: float) -> int:
        """run.sh는 떼어 낸 프로세스를 켜고 바로 돌아온다. 멈춰 있는 것을 확인한 뒤에만 부른다."""
        out = self.out(run.name)
        (out / "run.pid").unlink(missing_ok=True)
        ends = out / "deadline"   # run.sh가 처음 켤 때 적고 그 뒤로는 이것만 따른다. 기한을 바꿨으면 지워야 새로 적는다
        if ends.exists() and not (ends.read_text().strip().isdigit() and abs(int(ends.read_text()) - DEADLINE) < 600):
            ends.unlink()
        clean = {k: v for k, v in os.environ.items() if not k.startswith("FT_") or k == "FT_ENV"}
        data, model, folder = self.train_arguments(run)
        with (self.logs / "auto_start.log").open("ab") as log:
            return subprocess.run(
                [*self.run_command, data, model, folder, f"{(DEADLINE - now) / 3600:.4f}", "--min-free-gb", str(MIN_FREE_GB)],
                cwd=self.root, env={**clean, **TRAIN_ENV, "FT_LR": run.lr}, stdin=subprocess.DEVNULL, stdout=log,
                stderr=subprocess.STDOUT).returncode

    def stop_training(self, name: str) -> None:
        """train.py는 하던 문항까지만 하고 저장한 뒤 끝난다."""
        self.terminate(self.groups(name))

    def stop_work(self) -> None:
        self.terminate(self.work_groups())

    def terminate(self, groups: set[int]) -> None:
        for group in groups:
            with contextlib.suppress(ProcessLookupError):   # 찾은 뒤에 스스로 끝났다
                os.killpg(group, signal.SIGTERM)

    def collect(self, run: Run) -> int:
        data, model, folder = self.train_arguments(run)
        with (self.logs / "auto_start.log").open("ab") as log:
            return subprocess.run([*self.collect_command, "collect", "--data", data, "--model", model, "--out", folder],
                                  stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT).returncode

    def work_argv(self, name: str) -> list[str]:
        kind, model = name.split(" ")
        if kind == "judge":
            return [sys.executable, str(Path(__file__).resolve()), "judge", model]
        if kind == "convert":
            run = next(run for run, _ in RUNS if model_of(run) == model)
            return [*self.work_command, kind, model, str(self.out(run) / "final" / "best")]
        return [*self.work_command, kind, model, str(LIMIT)]

    def take_work_lock(self):
        for _ in range(5):
            lock = take_lock(self.work_lock)
            if lock:
                return lock
            self.sleep(1)   # report가 도는지 보느라 잠깐 잡았을 수 있다
        raise RuntimeError("변환과 채점의 잠금을 다른 프로그램이 쥐고 있다")

    def start_work(self, name: str) -> None:
        """떼어 내 켠다. 잠금을 물려주어, 켜는 순간부터 마지막 프로그램이 끝날 때까지 도는 중으로 보인다."""
        self.ollama_up()   # 잠금을 잡기 전에 켠다. Ollama는 계속 떠 있어서 잠금을 물려받으면 안 된다
        with self.take_work_lock() as lock, (self.logs / f"auto_{name.replace(' ', '_')}.log").open("ab") as log:
            subprocess.Popen(self.work_argv(name), cwd=self.root, stdin=subprocess.DEVNULL, stdout=log,
                             stderr=subprocess.STDOUT, start_new_session=True, pass_fds=[lock.fileno()])

    # ---- GPU와 Ollama

    def free_gb(self) -> float:
        shown = subprocess.run(["nvidia-smi", "-i", TRAIN_ENV["CUDA_VISIBLE_DEVICES"], "--query-gpu=memory.free",
                                "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True).stdout
        return int(shown) * 2**20 / 10**9

    def ask_ollama(self, path: str, body: dict | None = None) -> dict | None:
        """답이 없으면(꺼져 있으면) None."""
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(self.ollama + path, None if body is None else json.dumps(body).encode(), timeout=30) as reply:
                return json.loads(reply.read())
        except OSError:
            return None

    def unload(self) -> None:
        """Ollama는 쓰고 나서도 몇 분 동안 모델을 GPU에 둔다."""
        for model in (self.ask_ollama("/api/ps") or {}).get("models", []):
            self.ask_ollama("/api/generate", {"model": model["name"], "keep_alive": 0})

    def make_room(self) -> float:
        """학습을 켜기 전에 우리 모델을 내리고, 빈 GPU 메모리(GB)를 돌려준다."""
        self.unload()
        for _ in range(15):
            if self.free_gb() >= MIN_FREE_GB + 1:
                break
            self.sleep(2)
        return self.free_gb()

    def ollama_up(self) -> None:
        if self.ask_ollama("/api/version") is None:
            subprocess.run(["bash", str(self.root / "ollama_up.sh")], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL)
            for _ in range(15):
                self.sleep(2)
                if self.ask_ollama("/api/version") is not None:
                    break

    def ollama_down(self) -> None:
        self.terminate(self.ollama_groups())


def read_run(server: Server, name: str, lr: str) -> Run:
    out, run = server.out(name), Run(name, lr)
    run.alive = bool(server.groups(name))   # 파일보다 먼저 본다. 읽는 사이에 끝나면 다음 tick이 끝난 것을 본다
    log, evals = read_evals(out / "log.jsonl"), read_evals(out / "eval.jsonl")
    for line in log:
        if "loss" in line:
            run.losses[line["step"] - 1:] = [line["loss"]]   # 저장본에서 이어 돌면 그 뒤의 스텝을 다시 적는다
    run.evals = {e["step"]: e for e in evals}
    run.hours = sum(line.get("seconds", 0) for line in log + evals) / 3600
    run.aborted = bool(log) and log[-1].get("event") == "abort"
    report = read_json(out / "preflight.json") or {}
    checks = report.get("checks", {})
    run.no_memory = report.get("passed") is False and any("GPU 메모리" in c.get("detail", "") for c in checks.values())
    kept = complete_checkpoints(out)
    if kept:
        run.saved = max(kept)
        run.total = read_json(kept[run.saved] / CHECKPOINT_MARKER)["total_steps"]
    else:
        run.total = checks.get("plan", {}).get("steps", 0)
    final = read_json(out / "final" / "summary.json")
    if final and final["last_step"] == run.saved:   # 저장본이 더 생겼으면 전에 모아 둔 옛 결과다
        run.final = {"best_step": final["best_step"], "last_step": final["last_step"]}
    return run


def read_state(server: Server) -> State:
    working = server.working()   # 결과 파일보다 먼저 본다. 까닭은 read_run과 같다
    results, rows = {}, {}
    for model in [*(model_of(name) for name, _ in RUNS), ZERO_MODEL]:
        for kind in ("dev", "compare"):
            found = read_json(server.logs / f"score_{kind}_{model}.json")
            if found:
                results[f"{kind} {model}"] = {k: found[k] for k in ("n", "f1", "picked", "format_error", "seconds")}
            scored = server.root / "data" / "gemma1" / f"{kind}.{model}.jsonl"
            if scored.exists():
                rows[f"{kind} {model}"] = scored.read_bytes().count(b"\n")
        for kind in ("convert", "judge"):
            found = read_json(server.auto / f"{kind}_{model}.json")
            if found is not None:
                results[f"{kind} {model}"] = found
    return State(now=server.now(), boot=server.boot(), runs=[read_run(server, name, lr) for name, lr in RUNS],
                 events=read_evals(server.auto / "events.jsonl"), results=results, rows=rows,
                 paused=(server.auto / "pause").exists(), working=working)


def judge(root: Path, model: str) -> dict:
    """비교용 286문제에서 Qwen 2차와의 F1 차이와 95% 구간. 앞선 학습들을 가른 방법과 똑같이 계산한다."""
    def by_id(path: Path) -> dict[str, dict]:
        return {row["item_id"]: row for row in read_evals(path)}

    new, old = by_id(root / "data/gemma1" / f"compare.{model}.jsonl"), by_id(root / "data/exam_pick/tune.v2.rows.jsonl")
    if new.keys() != old.keys():
        raise ValueError(f"문항이 서로 다르다: {len(new)}개와 {len(old)}개")
    differences = [new[i]["f1"] - old[i]["f1_select"] for i in sorted(new)]
    n, draw = len(differences), random.Random(0)
    means = sorted(sum(draw.choices(differences, k=n)) / n for _ in range(10000))
    diff, low, high = sum(differences) / n, means[250], means[9750]
    errors = sum(row["format_error"] for row in new.values())
    return {"n": n, "f1": round(sum(row["f1"] for row in new.values()) / n, 4),
            "f1_qwen": round(sum(old[i]["f1_select"] for i in new) / n, 4), "diff": round(diff, 4), "low": round(low, 4),
            "high": round(high, 4), "format_error": errors, "passed": diff >= 0.02 and low > 0 and not errors}


# ---- 하기


def act(server: Server, state: State, action: Action) -> tuple[dict | None, str]:
    """할 일을 하고 (적을 일, 상태 한 줄)을 돌려준다."""
    kind, name = action.kind, action.name
    run = next((r for r in state.runs if r.name == name), None)
    event = {"event": kind, "name": name, **action.detail}
    if kind in ("stop", "night"):
        if run:
            server.stop_training(name)
        else:
            server.stop_work()
        return event, action.text
    if kind == "start":
        free = server.make_room()
        if free < MIN_FREE_GB + 1:
            last = next((e["event"] for e in reversed(state.events) if e["name"] == name), None)
            waits = {"event": "wait", "name": name, "free_gb": round(free, 1)}
            return None if last == "wait" else waits, f"{name}: GPU 빈 메모리를 기다리는 중 (빈 {free:.0f}GB, 필요 {MIN_FREE_GB + 1}GB)"
        if server.start_training(run, state.now):
            return {"event": "fail", "name": name, "step": run.saved}, f"{name} 학습이 켜지지 않음. logs/auto_start.log를 본다"
        return {**event, "lr": run.lr, "boot": state.boot}, action.text
    if kind == "collect":
        failed = server.collect(run)
        return {**event, "event": "fail"} if failed else event, action.text
    if kind == "work":
        server.start_work(name)
        return {"event": "start", "name": name, "boot": state.boot}, action.text
    if kind == "sleep":
        server.ollama_down()
        return None if state.events and state.events[-1]["event"] == "sleep" else event, action.text
    return event if kind == "finish" else None, action.text


def tick(server: Server) -> int:
    lock = take_lock(server.logs / "auto_tick.lock")
    if lock is None:   # 다른 tick이 하는 중이다. 상태만 알린다
        print(decide(read_state(server)).text)
        return 0
    with lock:
        state = read_state(server)

        def record(event: dict) -> None:
            state.events.append({"time": stamp(state.now), **event})
            append_event(server.auto / "events.jsonl", state.events[-1])

        for event in notes(state):
            record(event)
        action = decide(state)
        event, text = act(server, state, action)
        if event:
            record(event)
        draft = server.auto / "RUNS.md.tmp"
        draft.parent.mkdir(parents=True, exist_ok=True)
        draft.write_text(table(server, state, text), encoding="utf-8")
        os.replace(draft, server.auto / "RUNS.md")
        print(text)
        return QUIT if action.kind in ("done", "sleep") else 0


def report(server: Server) -> None:
    """첫 줄은 지금 상태(멈춰 있으면 다음 tick이 할 일)고, 그 아래는 RUNS.md와 같다."""
    state = read_state(server)
    text = decide(state).text
    print(text + "\n\n" + table(server, state, text))


# ---- 사람이 읽는 표 (logs/auto/RUNS.md)

EVENTS = {
    "adopt": "돌고 있던 것을 이어받음", "start": "켬", "stop": "저장하고 멈춤", "night": NIGHT_TEXT, "done": "끝남",
    "fail": "실패", "memory": "GPU 메모리가 모자라 멈춤", "power": "서버가 꺼져 끊김", "wait": "GPU 빈 메모리를 기다림",
    "reached": f"{TRIAL_STEP}스텝에 닿음", "collapse": "무너짐", "drop": "접음", "skip": "건너뜀", "choose": "이어 학습할 것을 고름",
    "collect": "기한이 되어 있는 저장본을 모음", "pause": "쉬기 시작", "resume": "쉬기 끝", "sleep": "밤이라 루프와 Ollama를 끔",
    "finish": "모두 끝"}
LABELS = {"step": "스텝", "best_step": "가장 좋은 스텝", "hours": "시간", "loss": "30스텝 평균 손실", "id_loss": "상품 번호 손실",
          "free_gb": "빈 GB", "f1": "F1", "format_error": "형식 오류", "diff": "Qwen 2차와의 차이", "why": "까닭"}


def remaining(state: State) -> list[str]:
    main, *trials = state.runs
    decided, best = winner(state)
    left = [f"{main.name} 끝까지 학습"] if outcome(state, main, "end") is None else []
    if left or next_work(state, main) or next_work(state, None):
        left.append(f"{main.name} 변환과 채점")
    left += [f"{t.name} {TRIAL_STEP}스텝까지" for t in trials if outcome(state, t, "trial") is None]
    if not decided:
        left.append("나은 쪽을 골라 끝까지 이어 학습하고 채점")
    elif best and (outcome(state, best, "end") is None or next_work(state, best)):
        left.append(f"{best.name} 끝까지 이어 학습하고 채점")
    return [*left, "쓸 모델 정하기"]


def table(server: Server, state: State, text: str) -> str:
    def row(*cells) -> str:
        return "| " + " | ".join(map(str, cells)) + " |"

    def head(*cells) -> list[str]:
        return [row(*cells), row(*["---"] * len(cells))]

    done = any(e["event"] == "finish" for e in state.events) and decide(state).kind in ("done", "sleep")
    page = ["# 학습 기록", "", f"{stamp(state.now)[:16].replace('T', ' ')} 기준. auto.py가 만들며, 고쳐도 다음에 덮인다.", "",
            f"- **지금:** {text}", f"- **남은 일:** {'없음' if done else ', '.join(remaining(state))}",
            f"- **기한:** {stamp(DEADLINE)[:16].replace('T', ' ')} (서버가 열려 있을 시간 {open_hours(state.now):.1f}시간)", ""]

    page += ["## 학습", "", *head("학습", "학습률", "스텝", "걸린 시간", "상태", "까닭")]
    for run in state.runs:
        mine = [e for e in state.events if e["name"] == run.name and e["event"] not in ("eval", "choose")]
        page.append(row(run.name, run.lr, f"{run.step}/{run.total or '?'}", f"{run.hours:.1f}시간",
                        EVENTS[mine[-1]["event"]] if mine else "아직 안 함", mine[-1].get("why", "") if mine else ""))
    settings = ((read_json(server.out(state.runs[0].name) / "preflight.json") or {}).get("identity") or {}).get("settings", {})
    if settings:
        page += ["", f"모두 같은 설정: 에포크(epoch) {settings['max_epochs']}, 한 스텝 {settings['accumulation']}문항, LoRA r {settings['r']}과 "
                     f"알파 {settings['alpha']}, 시드(seed) {settings['seed']}, 한 에포크에 저장 {settings['saves_per_epoch']}번, 상품 설명 {LIMIT}자"]

    for key, name in (("id_loss", "상품 번호 손실(id_loss)"), ("loss", "전체 손실(loss)")):
        page += ["", f"## 검증 {name}", "", *head("스텝", *(r.name for r in state.runs))]
        for step in sorted({s for r in state.runs for s in r.evals if s % 60 == 0 or s == r.total}):
            page.append(row(step, *(f"{r.evals[step][key]:.4f}" if step in r.evals else "" for r in state.runs)))

    page += ["", "## 점수", "", *head("모델", "문제", "F1", "형식 오류", "고른 수", "문제당 초")]
    for name, got in state.results.items():
        kind, model = name.split(" ")
        if kind in ("dev", "compare"):
            page.append(row(model, WORKS[kind].removesuffix(" 채점"), f"{got['f1']:.4f}", got["format_error"], got["picked"], got["seconds"]))
    page += ["", *head("모델", "Qwen 2차와의 차이", "95% 구간", "형식 오류", "판정")]
    for name, got in state.results.items():
        if name.startswith("judge "):
            page.append(row(name.split(" ")[1], f"{got['diff']:+.4f}", f"{got['low']:+.4f} ~ {got['high']:+.4f}", got["format_error"],
                            "합격" if got["passed"] else "불합격"))

    page += ["", "## 일어난 일", "", *head("때", "무엇", "한 일", "자세히")]
    for e in state.events:
        if e["event"] != "eval":
            detail = ", ".join(f"{label} {e[key]}" for key, label in LABELS.items() if e.get(key) is not None)
            page.append(row(e["time"][5:16].replace("T", " "), title(e["name"]), EVENTS[e["event"]], detail))
    return "\n".join(page) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="학습, 변환, 채점, 다음 학습을 잇는다. 서버의 server/auto.sh가 부른다.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("tick", help="할 일 하나를 한다")
    commands.add_parser("report", help="지금 상태와 기록을 보여 준다. 아무것도 바꾸지 않는다")
    commands.add_parser("judge", help="tick이 부른다").add_argument("model")
    args = parser.parse_args(argv)
    server = Server(Path(os.environ["FINSAFE"]))
    if args.command == "tick":
        return tick(server)
    if args.command == "report":
        report(server)
    else:
        server.auto.mkdir(parents=True, exist_ok=True)
        write_json(server.auto / f"judge_{args.model}.json", judge(server.root, args.model))
    return 0


if __name__ == "__main__":
    sys.exit(main())
