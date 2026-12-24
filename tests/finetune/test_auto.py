"""학습, 변환, 채점, 다음 학습을 잇는 자동화(finetune/auto.py). 규칙은 docs/specs/2026-12-24-auto-training.md에 있다."""
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from finetune.auto import (
    KST, QUIT, Run, Server, State, append_event, decide, final_model, judge, notes, open_hours, read_state, report, stamp,
    take_lock, tick)
from finetune.train import complete_checkpoints, finish_checkpoint, read_evals
from test_train import BASH, FAKE_SETSID, until


def kst(text):
    return datetime.fromisoformat(text).replace(tzinfo=KST).timestamp()


T0 = kst("2026-12-24T18:00")
HOUR = 3600
MAIN, HIGH, LOW = "gemma1", "gemma-lr1e4", "gemma-lr25e6"
M1, M_HIGH, M_LOW, ZERO = "ft-gemma1-12b", "ft-gemma-lr1e4-12b", "ft-gemma-lr25e6-12b", "ft-zero-g12"


def run(name=MAIN, step=0, id180=None, loss=0.30, **rest):
    lr = {MAIN: "5e-5", HIGH: "1e-4", LOW: "2.5e-5"}[name]
    evals = {180: {"loss": 0.25, "id_loss": id180}} if id180 is not None else {}
    return Run(name, lr, **{"losses": [loss] * step, "evals": evals, "saved": step // 60 * 60, "total": 719 if step else 0, **rest})


def finished(name=MAIN, id180=0.30, **rest):
    # 6과 2/3시간이 걸렸다. 여유 1.2배를 두면 처음부터 끝까지 8.0시간이다
    return run(name, 719, id180, **{"final": {"best_step": 660, "last_step": 719}, "saved": 719, "hours": 8 / 1.2, **rest})


def event(kind, name, hours=0.0, **numbers):
    return {"time": stamp(T0 + hours * HOUR), "event": kind, "name": name, **numbers}


def score(f1, errors=0):
    return {"n": 200, "f1": f1, "format_error": errors, "picked": 2.5, "seconds": 1.0}


def verdict(passed):
    return {"diff": 0.03 if passed else 0.0, "low": 0.01, "high": 0.05, "format_error": 0, "passed": passed}


def scored(model, dev=0.66, passed=False):
    return {f"convert {model}": {}, f"dev {model}": score(dev), f"compare {model}": score(0.65), f"judge {model}": verdict(passed)}


ZERO_SCORED = {f"dev {ZERO}": score(0.60), f"compare {ZERO}": score(0.61)}


def state(main=None, high=None, low=None, now=T0, **rest):
    return State(now=now, boot="b1", runs=[main or run(), high or run(HIGH), low or run(LOW)], **rest)


def after_main(high=None, low=None, dev=0.66, passed=False, **rest):
    """본 학습의 채점까지 끝난 뒤."""
    results = {**scored(M1, dev, passed), **ZERO_SCORED, **rest.pop("results", {})}
    return state(finished(), high, low, results=results, **rest)


def todo(s):
    action = decide(s)
    return action.kind, action.name


# ---- 본 학습


def test_a_running_main_run_is_left_alone():
    assert todo(state(run(step=143, alive=True))) == ("wait", MAIN)


def test_a_main_run_that_stopped_is_started_again_to_the_end():
    action = decide(state(run(step=143)))
    assert (action.kind, action.name, action.detail["goal"], action.detail["step"]) == ("start", MAIN, "end", 120)


def test_a_finished_run_is_not_touched_while_it_still_writes_answers():
    assert todo(state(finished(alive=True))) == ("wait", MAIN)


def test_scoring_follows_the_main_run_then_the_first_comparison_starts():
    results, seen = {}, []
    for _ in range(6):
        kind, name = todo(state(finished(), results=results))
        assert kind == "work"
        seen.append(name)
        results[name] = verdict(False) if name.startswith("judge") else score(0.6)
    assert seen == [f"convert {M1}", f"dev {M1}", f"compare {M1}", f"judge {M1}", f"dev {ZERO}", f"compare {ZERO}"]
    action = decide(state(finished(), results=results))
    assert (action.kind, action.name, action.detail["goal"]) == ("start", HIGH, "trial")


def test_nothing_starts_while_a_conversion_or_a_scoring_runs():
    assert todo(state(finished(), working=True, events=[event("start", f"dev {M1}")])) == ("wait", f"dev {M1}")
    assert todo(after_main(working=True))[0] == "wait"


# ---- 비교 학습과 고르기


def test_a_comparison_run_goes_on_until_the_step_180_loss_is_written():
    earlier = {60: {"loss": 0.3, "id_loss": 0.35}, 120: {"loss": 0.3, "id_loss": 0.33}}
    assert todo(after_main(run(HIGH, 180, evals=earlier, alive=True))) == ("wait", HIGH)
    assert todo(after_main(run(HIGH, 181, 0.29, alive=True))) == ("stop", HIGH)


def test_the_stop_signal_is_not_repeated_until_five_minutes_pass():
    high = run(HIGH, 181, 0.29, alive=True)
    assert todo(after_main(high, events=[event("stop", HIGH)], now=T0 + 200)) == ("wait", HIGH)
    assert todo(after_main(high, events=[event("stop", HIGH)], now=T0 + 301)) == ("stop", HIGH)


def test_a_comparison_run_stopped_at_180_is_not_started_again_and_the_next_one_starts():
    s = after_main(run(HIGH, 181, 0.29), events=[event("start", HIGH, boot="b1"), event("stop", HIGH)])
    assert todo(s) == ("start", LOW)
    assert "fail" not in [e["event"] for e in notes(s)]


@pytest.mark.parametrize("high, low, best", [(0.28, 0.27, LOW), (0.28, 0.29, HIGH), (0.28, 0.28, HIGH),
                                             (0.31, 0.29, LOW), (0.31, 0.32, None), (0.30, 0.30, None)])
def test_the_lower_id_loss_at_180_goes_on_only_when_it_beats_the_main_run(high, low, best):
    s = after_main(run(HIGH, 181, high), run(LOW, 182, low))   # 본 학습은 0.30
    action = decide(s)
    assert (action.kind, action.name) == (("start", best) if best else ("finish", "Qwen 2차"))
    if best:
        assert action.detail["goal"] == "end"


def test_only_step_180_decides_not_a_later_loss():
    high = run(HIGH, 181, 0.31, evals={180: {"id_loss": 0.31, "loss": 0.2}, 181: {"id_loss": 0.10, "loss": 0.2}})
    assert todo(after_main(high, run(LOW, 181, 0.32)))[0] == "finish"


def test_a_step_180_loss_that_is_not_a_number_is_never_chosen():
    assert todo(after_main(run(HIGH, 181, float("nan")), run(LOW, 181, 0.29))) == ("start", LOW)


def test_the_chosen_run_is_not_stopped_at_180_again():
    s = after_main(run(HIGH, 240, 0.28, alive=True), run(LOW, 181, 0.29), events=[event("start", HIGH, goal="end")])
    assert todo(s) == ("wait", HIGH)


def test_a_run_going_to_the_end_is_not_stopped_when_a_new_run_is_added():
    s = after_main(run(HIGH, 240, 0.28, alive=True), run(LOW, 181, 0.29), events=[event("start", HIGH, goal="end")])
    s.runs.append(Run("gemma-new", "7e-5"))
    assert todo(s) == ("wait", HIGH)


def test_a_comparison_with_another_number_of_steps_is_not_used():
    s = after_main(run(HIGH, 60, total=650, alive=True))
    assert todo(s) == ("stop", HIGH)
    s = after_main(run(HIGH, 181, 0.10, total=650), run(LOW, 181, 0.32))
    assert todo(s)[0] == "finish"
    assert any(e["event"] == "drop" and e["name"] == HIGH and "650" in e["why"] for e in notes(s))


# ---- 둘째 모델의 채점과 마지막 판정


def second(dev=None, second_passed=None, **rest):
    results = {f"convert {M_HIGH}": {}}
    if dev is not None:
        results[f"dev {M_HIGH}"] = score(dev)
    if second_passed is not None:
        results |= {f"compare {M_HIGH}": score(0.66), f"judge {M_HIGH}": verdict(second_passed)}
    return after_main(finished(HIGH, 0.28), run(LOW, 181, 0.29), results=results, **rest)


def test_the_second_model_is_converted_and_scored_on_the_200_first():
    s = after_main(finished(HIGH, 0.28), run(LOW, 181, 0.29))
    assert todo(s) == ("work", f"convert {M_HIGH}")
    assert todo(second()) == ("work", f"dev {M_HIGH}")


@pytest.mark.parametrize("dev, action", [(0.65, ("finish", "Qwen 2차")), (0.66, ("finish", "Qwen 2차")),
                                         (0.67, ("work", f"compare {M_HIGH}"))])
def test_the_second_model_must_win_the_200_before_the_286(dev, action):
    assert todo(second(dev)) == action   # gemma1은 0.66


@pytest.mark.parametrize("dev2, pass1, pass2, model", [
    (0.67, True, True, M_HIGH), (0.67, True, False, M1), (0.67, False, True, M_HIGH), (0.67, False, False, "Qwen 2차"),
    (0.66, True, None, M1), (0.65, False, None, "Qwen 2차")])
def test_the_model_to_use(dev2, pass1, pass2, model):
    s = second(dev2, pass2, passed=pass1)
    assert final_model(s) == model
    assert todo(s) == ("finish", model)


def test_after_the_end_is_written_nothing_is_left():
    s = second(0.67, True, events=[event("finish", M_HIGH)])
    assert todo(s)[0] == "done"


# ---- 무너짐


@pytest.mark.parametrize("losses, collapsed", [
    ([0.30] * 90 + [0.45] * 30, False),             # 120스텝까지는 보지 않는다
    ([0.30] * 91 + [0.45] * 30, True),
    ([0.43] * 90 + [0.35] * 60, False),             # 학습률이 낮아 늦게 배우기 시작한 것은 무너진 것이 아니다
    ([0.30] * 100 + [0.40] * 60, False),            # 0.40을 넘어야 한다
    ([0.30] * 130 + [1.90] + [0.30] * 20, False),   # 한 번 튀어도 평균이 낮으면 둔다
    ([0.30] * 120 + [0.60] * 20 + [0.30] * 40, True)])   # 넘었던 적이 있으면 돌아와도 무너진 것이다
def test_collapse_is_the_mean_of_30_steps_after_120(losses, collapsed):
    s = state(run(losses=losses, alive=True, step=0, total=719))
    assert (todo(s) == ("stop", MAIN)) is collapsed
    assert any(e["event"] == "collapse" for e in notes(s)) is collapsed


def broken(name, step=150, **rest):
    return run(name, step, loss=0.43, **rest)


def test_a_collapsed_run_is_stopped_and_never_started_again():
    assert todo(after_main(broken(HIGH, alive=True))) == ("stop", HIGH)
    s = after_main(broken(HIGH), events=[event("start", HIGH, boot="b1")])
    assert todo(s) == ("start", LOW)   # 학습률이 더 작은 쪽은 한다
    assert [e["event"] for e in notes(s) if e["name"] == HIGH] == ["collapse"]


def test_an_aborted_run_with_a_final_folder_is_a_collapse_not_a_success():
    s = state(finished(aborted=True), events=[event("start", MAIN, boot="b1")])
    assert todo(s) == ("work", f"dev {ZERO}")
    kinds = [e["event"] for e in notes(s) if e["name"] == MAIN]
    assert "collapse" in kinds and "done" not in kinds


def test_when_the_main_run_collapses_the_larger_rate_is_skipped_and_the_smaller_one_runs_to_the_end():
    s = state(broken(MAIN), results=ZERO_SCORED)
    assert todo(s) == ("start", LOW)
    assert any(e["event"] == "skip" and e["name"] == HIGH for e in notes(s))
    s = state(broken(MAIN), low=run(LOW, 181, 0.35), results=ZERO_SCORED)
    action = decide(s)
    assert (action.kind, action.name, action.detail["goal"]) == ("start", LOW, "end")


def test_without_a_main_model_the_second_is_scored_on_both_sets():
    s = state(broken(MAIN), low=finished(LOW, 0.35), results={**ZERO_SCORED, f"convert {M_LOW}": {}, f"dev {M_LOW}": score(0.5)})
    assert todo(s) == ("work", f"compare {M_LOW}")


def test_when_the_chosen_run_collapses_the_other_one_is_considered():
    s = after_main(broken(HIGH, 300, id180=0.28), run(LOW, 181, 0.29))
    assert todo(s) == ("start", LOW)
    s = after_main(broken(HIGH, 300, id180=0.28), run(LOW, 181, 0.31))
    assert todo(s)[0] == "finish"


def test_when_the_chosen_run_keeps_failing_the_other_one_is_considered():
    s = after_main(run(HIGH, 250, 0.28), run(LOW, 181, 0.29), now=T0 + HOUR,
                   events=[event("start", HIGH, goal="end"), *failed(5, 240, HIGH)])
    assert todo(s) == ("start", LOW)


# ---- 기한

END = kst("2026-12-24T21:00")   # 밤이 끼지 않게 이 시험들에서만 당긴다


@pytest.fixture
def near_end(monkeypatch):
    monkeypatch.setattr("finetune.auto.DEADLINE", END)


def test_a_comparison_starts_only_when_a_whole_run_fits(near_end):
    # 한 번 끝까지 도는 데 8.0 + 0.6시간. 스텝 수가 줄면 학습률이 줄어드는 모양도 달라져 견줄 수 없다
    assert todo(after_main(now=END - 8.7 * HOUR)) == ("start", HIGH)
    s = after_main(now=END - 8.5 * HOUR)
    assert todo(s)[0] == "finish"
    skipped = [e for e in notes(s) if e["event"] == "skip"]
    assert [e["name"] for e in skipped] == [HIGH, LOW] and all("기한" in e["why"] for e in skipped)


def test_a_running_comparison_is_not_stopped_because_the_time_grew_short(near_end):
    assert todo(after_main(run(HIGH, 119, alive=True), now=END - 2 * HOUR)) == ("wait", HIGH)


def test_the_chosen_run_goes_on_only_when_the_rest_fits(near_end):
    def at(hours):   # 180스텝까지 했으니 남은 것은 8.0 × 539/719 + 0.6 = 6.6시간
        return after_main(run(HIGH, 181, 0.28, saved=181), run(LOW, 181, 0.29), now=END - hours * HOUR)
    assert todo(at(6.7)) == ("start", HIGH)
    assert todo(at(6.5))[0] == "finish"
    assert any(e["event"] == "skip" and "기한" in e["why"] for e in notes(at(6.5)))


def test_a_run_already_going_to_the_end_is_started_again_until_the_last_minutes(near_end):
    for s in (state(run(step=600), now=END - 0.4 * HOUR),
              after_main(run(HIGH, 600, 0.28), run(LOW, 181, 0.29), events=[event("start", HIGH, goal="end")],
                         now=END - 0.4 * HOUR)):
        assert todo(s)[0] == "start"


def test_when_the_time_is_over_the_checkpoints_so_far_are_collected(near_end):
    assert todo(state(run(step=600), now=END - 0.2 * HOUR)) == ("collect", MAIN)
    s = state(run(step=30, saved=0), now=END - 0.2 * HOUR)
    assert todo(s) == ("work", f"dev {ZERO}")
    assert any(e["event"] == "skip" and e["name"] == MAIN for e in notes(s))


@pytest.mark.parametrize("now, deadline, hours", [
    ("2026-12-24T18:00", "2026-12-24T21:00", 3),
    ("2026-12-24T18:00", "2026-12-25T10:00", 3 + 40 / 60 + 2),          # 21:40에 꺼지고 다음 날 8시부터 센다
    ("2026-12-24T23:00", "2026-12-25T10:00", 2),
    ("2026-12-25T18:00", "2026-12-28T10:00", 3 + 40 / 60 + 2),          # 토요일과 일요일은 열리지 않는다
    ("2026-12-26T10:00", "2026-12-26T15:00", 5),                        # 그래도 켜져 있으면 오늘은 센다
    ("2026-12-28T09:00", "2026-12-26T15:00", 0)])
def test_only_the_hours_the_server_is_open_are_counted(monkeypatch, now, deadline, hours):
    monkeypatch.setattr("finetune.auto.DEADLINE", kst(deadline))
    assert open_hours(kst(now)) == pytest.approx(hours)


# ---- 밤 (21:40에 끄고, 21:10부터 08:00까지는 학습을 켜지 않는다)


def test_at_2140_a_running_run_is_saved_and_stopped():
    assert todo(state(run(step=300, alive=True), now=kst("2026-12-24T21:39"))) == ("wait", MAIN)
    assert todo(state(run(step=300, alive=True), now=kst("2026-12-24T21:40"))) == ("night", MAIN)
    assert todo(state(run(step=300, alive=True), now=kst("2026-12-25T02:00"))) == ("night", MAIN)


def test_the_night_signal_is_not_repeated_until_five_minutes_pass():
    s = state(run(step=300, alive=True), now=kst("2026-12-24T21:41"), events=[event("night", MAIN, 3 + 40 / 60)])
    assert todo(s) == ("wait", MAIN)
    s.now = kst("2026-12-24T21:46")
    assert todo(s) == ("night", MAIN)


def test_a_conversion_or_a_scoring_is_stopped_at_night_too():
    name = f"dev {M1}"
    s = state(finished(), working=True, events=[event("start", name, boot="b1")], now=kst("2026-12-24T21:39"))
    assert todo(s) == ("wait", name)
    s.now = kst("2026-12-24T21:40")
    assert todo(s) == ("night", name)
    s.events.append(event("night", name, 3 + 40 / 60))
    s.now += 60
    assert todo(s) == ("wait", name)


def test_when_everything_has_stopped_the_night_begins_and_nothing_starts():
    for now in ("2026-12-24T21:42", "2026-12-25T07:59"):
        assert todo(state(run(step=300), now=kst(now)))[0] == "sleep"
        assert todo(state(finished(), now=kst(now)))[0] == "sleep"
    assert todo(state(run(step=300), now=kst("2026-12-25T08:00"))) == ("start", MAIN)


def test_no_training_starts_after_2110_but_scoring_does():
    assert todo(state(run(step=300), now=kst("2026-12-24T21:09"))) == ("start", MAIN)
    assert todo(state(run(step=300), now=kst("2026-12-24T21:10"))) == ("wait", MAIN)
    assert todo(after_main(now=kst("2026-12-24T21:10"))) == ("wait", HIGH)
    assert todo(state(finished(), now=kst("2026-12-24T21:39"))) == ("work", f"convert {M1}")


def test_the_night_stop_is_neither_a_failure_nor_a_collapse_nor_a_stop_at_180():
    s = state(run(step=300, saved=300), now=kst("2026-12-24T21:42"),
              events=[event("start", MAIN, boot="b1"), event("night", MAIN, 3 + 40 / 60)])
    assert notes(s) == []
    s.now, s.boot = kst("2026-12-28T09:00"), "b2"   # 며칠 뒤에 다시 켜졌다
    assert [e for e in notes(s) if e["name"] == MAIN] == []


@pytest.mark.parametrize("kind", ["night", "stop"])
def test_a_run_that_is_still_saving_is_not_taken_over_again(kind):
    s = state(run(step=300, alive=True), now=kst("2026-12-24T21:41"),
              events=[event("start", MAIN, boot="b1"), event(kind, MAIN, 3 + 40 / 60)])
    assert notes(s) == []


def test_after_days_off_the_chain_goes_on_where_it_was(monkeypatch):
    monkeypatch.setattr("finetune.auto.DEADLINE", kst("2026-12-31T15:00"))
    s = state(run(step=300, saved=300), now=kst("2026-12-28T09:00"), events=[event("night", MAIN, 3 + 40 / 60)])
    s.boot = "b2"
    action = decide(s)
    assert (action.kind, action.name, action.detail["step"]) == ("start", MAIN, 300)


def test_after_the_deadline_passed_while_it_was_off_the_checkpoint_is_collected():
    s = state(run(step=300, saved=300), now=kst("2026-12-28T09:00"), events=[event("night", MAIN, 3 + 40 / 60)])
    assert todo(s) == ("collect", MAIN)


# ---- 실패


def failed(times, step=120, name=MAIN):
    return [event("fail", name, i * 0.1, step=step) for i in range(times)]


def test_a_dead_run_is_a_failure_and_starts_again_after_five_minutes():
    s = state(run(step=143), events=[event("start", MAIN, boot="b1")])
    assert [(e["event"], e["step"]) for e in notes(s)] == [("fail", 120)]
    s = state(run(step=143), events=failed(1), now=T0 + 200)
    assert todo(s) == ("wait", MAIN)
    s.now = T0 + 301
    assert todo(s) == ("start", MAIN)


def test_five_failures_at_the_same_place_end_the_run():
    assert todo(after_main(run(HIGH, 143), events=failed(4, name=HIGH), now=T0 + HOUR)) == ("start", HIGH)
    s = after_main(run(HIGH, 143), events=failed(5, name=HIGH), now=T0 + HOUR)
    assert todo(s) == ("start", LOW)
    assert any(e["event"] == "drop" and e["name"] == HIGH for e in notes(s))


def test_failures_at_an_earlier_place_do_not_count():
    s = after_main(run(HIGH, 143), events=failed(4, 60, HIGH) + failed(1, 120, HIGH), now=T0 + HOUR)
    assert todo(s) == ("start", HIGH)


def test_failures_before_a_pause_do_not_count():
    s = after_main(run(HIGH, 143), events=[*failed(5, name=HIGH), event("pause", "", 1), event("resume", "", 1.1)], now=T0 + 2 * HOUR)
    assert todo(s) == ("start", HIGH)


def test_a_main_run_that_keeps_failing_gives_way_to_the_comparisons():
    s = state(run(step=143), run(HIGH, 181, 0.40), run(LOW, 181, 0.35), events=failed(5), now=T0 + HOUR, results=ZERO_SCORED)
    assert todo(s) == ("start", LOW)


def test_a_server_that_was_off_is_not_a_failure():
    s = state(run(step=143), events=[event("start", MAIN, boot="before")])
    assert [e["event"] for e in notes(s)] == ["power"]
    s.events += [event("power", MAIN)]
    assert todo(s) == ("start", MAIN)   # 기다리지 않고 바로


def test_too_little_gpu_memory_is_not_a_failure_but_waits():
    s = state(run(HIGH, 0, no_memory=True), events=[event("start", HIGH, boot="b1")])
    s.runs = [finished(), s.runs[0], run(LOW)]
    assert [e["event"] for e in notes(s) if e["name"] == HIGH] == ["memory"]
    s = after_main(events=[event("memory", HIGH, i * 0.1) for i in range(9)], now=T0 + HOUR)
    assert todo(s) == ("start", HIGH)
    s.now = T0 + 0.8 * HOUR + 100
    assert todo(s) == ("wait", HIGH)


def test_scoring_that_fails_is_tried_five_times_then_the_chain_goes_on():
    name = f"convert {M1}"
    s = state(finished(), events=[event("start", name, boot="b1")])
    assert [(e["event"], e["name"]) for e in notes(s) if e["name"] == name] == [("fail", name)]
    s = state(finished(), events=failed(4, 0, name), now=T0 + HOUR)
    assert todo(s) == ("work", name)
    s = state(finished(), events=failed(5, 0, name), now=T0 + HOUR)
    assert todo(s) == ("work", f"dev {ZERO}")   # 변환이 안 되면 그 모델의 채점은 없다
    assert any(e["event"] == "drop" and e["name"] == name for e in notes(s))


def test_scoring_that_moved_forward_did_not_fail_at_the_same_place():
    name = f"dev {M1}"
    s = state(finished(), results={f"convert {M1}": {}}, rows={name: 150}, events=failed(5, 100, name), now=T0 + HOUR)
    assert todo(s) == ("work", name)


# ---- 쉬기


def test_pause_stops_the_run_and_starts_nothing():
    assert todo(state(run(step=143, alive=True), paused=True)) == ("stop", MAIN)
    assert todo(state(run(step=143), paused=True))[0] == "wait"
    assert todo(state(finished(), paused=True))[0] == "wait"


def test_a_paused_run_goes_on_after_the_file_is_removed():
    s = state(run(step=143, saved=143), events=[event("start", MAIN, boot="b1"), event("pause", ""), event("stop", MAIN)])
    assert [e["event"] for e in notes(s)] == ["resume"]
    assert todo(s) == ("start", MAIN)


# ---- 적을 일


def written(s):
    """적을 일을 모두 적은 뒤의 상태."""
    s.events += [{"time": stamp(s.now), **e} for e in notes(s)]
    return s


def test_a_run_that_was_already_going_is_taken_over():
    s = state(run(step=143, alive=True))
    assert [(e["event"], e["step"], e["boot"]) for e in notes(s)] == [("adopt", 143, "b1")]


def test_nothing_is_written_twice(near_end):
    for s in (state(run(step=143, id180=0.3, alive=True)), after_main(broken(HIGH), run(LOW, 181, 0.31)),
              state(finished(), paused=True), second(0.67, True), after_main(now=END - HOUR),
              after_main(events=failed(5, 0, HIGH))):
        written(s).now += HOUR   # 시간이 흘러도 달라진 것이 없으면 적을 것도 없다
        assert notes(s) == []


def test_a_collapse_is_written_with_the_step_and_the_mean_where_it_happened():
    s = state(run(losses=[0.30] * 120 + [0.50] * 60, total=719))
    collapse, = [e for e in notes(s) if e["event"] == "collapse"]
    assert (collapse["step"], collapse["loss"]) == (136, 0.4067)   # (0.30 × 14 + 0.50 × 16) / 30. 135스텝까지는 0.40이다


def test_a_new_comparison_makes_a_new_choice():
    s = written(after_main(run(HIGH, 181, 0.31), run(LOW, 181, 0.32)))
    s.runs.append(Run("gemma-new", "7e-5", losses=[0.3] * 181, evals={180: {"loss": 0.2, "id_loss": 0.33}}, saved=181, total=719))
    assert [e["event"] for e in notes(s)] == ["eval", "reached", "choose"]


def test_every_validation_loss_and_score_is_written():
    s = written(second(0.67, True))
    assert {(e["name"], e["step"]) for e in s.events if e["event"] == "eval"} == {(MAIN, 180), (HIGH, 180), (LOW, 180)}
    done = {e["name"]: e for e in s.events if e["event"] == "done"}
    assert done[f"dev {M_HIGH}"]["f1"] == 0.67 and done[MAIN]["best_step"] == 660


def test_a_comparison_is_not_called_skipped_before_its_turn(near_end):
    slow = run(step=100, alive=True, hours=5)   # 이 속도면 시간이 모자라 보이지만 본 학습이 끝나야 알 수 있다
    assert notes(state(slow, events=[event("start", MAIN, boot="b1")])) == []


def test_the_reason_for_the_choice_is_written_with_the_three_losses():
    s = after_main(run(HIGH, 181, 0.28), run(LOW, 181, 0.29))
    chosen = [e for e in notes(s) if e["event"] == "choose"]
    assert [e["name"] for e in chosen] == [HIGH]
    assert all(number in chosen[0]["why"] for number in ("0.3000", "0.2800", "0.2900"))


def test_times_are_written_in_korean_time():
    assert datetime.fromisoformat(stamp(T0)) == datetime(2026, 12, 24, 9, tzinfo=KST) + timedelta(hours=9)
    assert stamp(T0).startswith("2026-12-24T18:00:00")


# ---- 파일에서 읽기


def lines(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.writelines(json.dumps(row) + "\n" for row in rows)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def checkpoint(out, step, total=719):
    folder = out / "checkpoints" / f"step-{step:06d}"
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        (folder / name).write_text(f"{step}")
    finish_checkpoint(folder, {"step": step, "total_steps": total, "identity": {}})


def preflight(out, passed=True, detail="", steps=719):
    write(out / "preflight.json", {
        "passed": passed, "checks": {"gpu_memory": {"ok": passed, "detail": detail}, "plan": {"ok": True, "steps": steps}},
        "identity": {"settings": {"r": 16, "alpha": 16, "seed": 3407, "accumulation": 8, "max_epochs": 1, "saves_per_epoch": 12}}})


def finish_files(out, step=719):
    for kind in ("best", "last"):
        write(out / "final" / kind / "adapter_model.safetensors", 1)
    write(out / "final" / "summary.json", {"best_step": 660, "last_step": step, "answers_step": 660})


class Machine(Server):
    """프로세스와 GPU만 흉내 낸다. 켜는 명령은 가짜 프로그램으로 진짜 실행하고, 파일은 모두 진짜다."""

    def __init__(self, root):
        super().__init__(root)
        self.clock, self.booted, self.free, self.did = T0, "b1", 38.0, []
        self.run_command = [sys.executable, str(root / "fake_run.py")]
        self.work_command = [sys.executable, str(root / "fake_work.py")]
        self.collect_command = [sys.executable, str(Path(__file__).parents[2] / "finetune" / "train.py")]
        (root / "fake_run.py").write_text(FAKE_RUN, encoding="utf-8")
        (root / "fake_work.py").write_text(FAKE_WORK, encoding="utf-8")

    sleep = staticmethod(lambda seconds: None)

    def now(self):
        return self.clock

    def boot(self):
        return self.booted

    def groups(self, name):
        return {1} if (self.out(name) / "alive").exists() else set()

    def stop_training(self, name):
        out = self.out(name)
        step = max(e["step"] for e in read_evals(out / "log.jsonl"))
        if step not in complete_checkpoints(out):
            checkpoint(out, step)
        lines(out / "log.jsonl", [{"event": "signal", "step": 0}])
        (out / "alive").unlink()

    def stop_work(self):
        self.did.append("stop work")

    def free_gb(self):
        return self.free

    def unload(self):
        self.did.append("unload")

    def ollama_up(self):
        self.did.append("ollama up")

    def ollama_down(self):
        self.did.append("ollama down")

    def start_work(self, name):   # 떼어 내지 않고 끝날 때까지 기다린다
        subprocess.run(self.work_argv(name), cwd=self.root, env={**os.environ, "PYTHONUTF8": "1", "FINSAFE": str(self.root)}, check=False)

    def starts(self):
        return read_evals(self.root / "starts.jsonl")

    def works(self):
        path = self.root / "works"
        return path.read_text().splitlines() if path.exists() else []

    def events(self, *kinds):
        return [e for e in read_evals(self.auto / "events.jsonl") if not kinds or e["event"] in kinds]


# run.sh 대신 불린다: 자료 모델 결과 시간 --min-free-gb 27
FAKE_RUN = r"""
import json, os, sys
from pathlib import Path
data, model, out, hours, *rest = sys.argv[1:]
root = Path(__file__).parent
if (root / "refuse").exists():
    sys.exit(1)
Path(out).mkdir(parents=True, exist_ok=True)
(Path(out) / "alive").touch()
with (root / "starts.jsonl").open("a") as f:
    f.write(json.dumps({"name": Path(out).name, "data": Path(data).name, "model": Path(model).name, "hours": float(hours), "rest": rest,
                        "env": {k: v for k, v in os.environ.items() if k.startswith("FT_") or k == "CUDA_VISIBLE_DEVICES"}}) + "\n")
"""

# work.sh 대신 불린다: convert 모델 LoRA폴더 / dev|compare 모델 글자수
FAKE_WORK = r"""
import json, sys
from pathlib import Path
root = Path(__file__).parent
kind, model, last = sys.argv[1:]
with (root / "works").open("a") as f:
    f.write(f"{kind} {model}\n")
if (root / "broken").exists():
    sys.exit(1)
if kind == "convert":
    assert (Path(last) / "adapter_model.safetensors").exists()
    (root / f"logs/auto/convert_{model}.json").write_text("{}")
    sys.exit(0)
assert last == "300"
f1 = json.loads((root / "scores.json").read_text())[f"{kind} {model}"]
(root / "data/gemma1").mkdir(parents=True, exist_ok=True)
with (root / f"data/gemma1/{kind}.{model}.jsonl").open("w") as f:
    for i in range(286):
        f.write(json.dumps({"item_id": f"secret-{i}", "f1": min(1, f1 + i % 3 / 100), "format_error": False, "picked_ids": ["S-secret"]}) + "\n")
(root / f"logs/score_{kind}_{model}.json").write_text(json.dumps(
    {"n": 286, "f1": f1, "f1_random": 0.3, "picked": 2.5, "format_error": 0, "seconds": 1.2, "by_risk_type": {}}))
"""


@pytest.fixture
def machine(tmp_path, monkeypatch):
    monkeypatch.setattr("finetune.auto.DEADLINE", kst("2026-12-31T15:00"))
    return Machine(tmp_path)


def test_a_training_folder_is_read(machine):
    out = machine.out(MAIN)
    preflight(out)
    lines(out / "log.jsonl", [{"step": s, "loss": 0.5, "seconds": 36} for s in range(1, 151)])
    lines(out / "log.jsonl", [{"event": "signal", "step": 150, "hours": 1}])
    lines(out / "log.jsonl", [{"step": s, "loss": 0.2, "seconds": 36} for s in range(121, 131)])   # 120에서 이어 돌았다
    with (out / "log.jsonl").open("a") as file:
        file.write('{"step": 131, "lo')   # 꺼지면서 반쯤 쓴 줄
    lines(out / "eval.jsonl", [{"step": 60, "loss": 0.3, "id_loss": 0.4, "items": 100, "seconds": 90}])
    checkpoint(out, 60)
    checkpoint(out, 120)
    (out / "checkpoints" / "step-000130").mkdir()   # 쓰다 만 저장본
    found = read_state(machine).runs[0]
    assert found.step == 130 and found.losses[119:121] == [0.5, 0.2]
    assert (found.saved, found.total, found.alive, found.final, found.aborted) == (120, 719, False, None, False)
    assert found.evals[60]["id_loss"] == 0.4
    assert found.hours == pytest.approx((160 * 36 + 90) / 3600)


def test_a_folder_that_does_not_exist_yet_is_an_empty_run(machine):
    assert read_state(machine).runs[1] == Run(HIGH, "1e-4")


def test_the_abort_of_train_py_is_seen(machine):
    lines(machine.out(MAIN) / "log.jsonl", [{"step": 1, "loss": 0.3, "seconds": 1}, {"event": "abort", "step": 1, "hours": 0}])
    assert read_state(machine).runs[0].aborted


@pytest.mark.parametrize("detail, memory", [("빈 GPU 메모리가 20.0GB다. 27.0GB가 필요하다", True),
                                            ("GPU 메모리가 모자란다", True), ("종료 코드 1", False)])
def test_a_preflight_without_gpu_memory_is_told_apart(machine, detail, memory):
    preflight(machine.out(HIGH), passed=False, detail=detail)
    assert read_state(machine).runs[1].no_memory is memory


def test_a_final_folder_older_than_the_last_checkpoint_does_not_count(machine):
    out = machine.out(HIGH)
    checkpoint(out, 120)
    write(out / "final" / "summary.json", {"best_step": 60, "last_step": 120})
    assert read_state(machine).runs[1].final == {"best_step": 60, "last_step": 120}
    checkpoint(out, 181)
    assert read_state(machine).runs[1].final is None


def test_scores_and_half_done_rows_are_read(machine):
    write(machine.logs / f"score_dev_{M1}.json", {"n": 200, "f1": 0.7, "picked": 2.4, "format_error": 1, "seconds": 2.0,
                                                  "f1_random": 0.3, "by_risk_type": {"안정형": {"n": 1, "f1": 1}}})
    lines(machine.root / "data/gemma1" / f"compare.{M1}.jsonl", [{"item_id": "a"}, {"item_id": "b"}])
    s = read_state(machine)
    assert s.results == {f"dev {M1}": {"n": 200, "f1": 0.7, "picked": 2.4, "format_error": 1, "seconds": 2.0}}
    assert s.rows[f"compare {M1}"] == 2


def test_a_line_cut_by_a_power_failure_does_not_spoil_the_next_event(machine):
    path = machine.auto / "events.jsonl"
    path.parent.mkdir(parents=True)
    path.write_bytes(b'{"time": "2026-12-24T18:00:00+09:00", "event": "start", "name": "a"}\n{"time": "2026')
    append_event(path, {"event": "stop", "name": "a"})
    assert [e["event"] for e in read_evals(path)] == ["start", "stop"]


def test_the_verdict_is_the_same_as_the_script_used_for_the_earlier_runs(machine):
    # 같은 파일을 전에 쓰던 gjudge.py에 넣어 얻은 값: 0.5400 - 0.4160 = +0.1240 (95% +0.0040 ~ +0.2480)
    new, old = machine.root / "data/gemma1" / f"compare.{M1}.jsonl", machine.root / "data/exam_pick/tune.v2.rows.jsonl"
    f1s = [[0, 0.4, 0.5, 0.8, 1][i * 7 % 5 if i % 3 else i // 3 % 5] for i in range(50)]
    lines(new, [{"item_id": f"q{i:02d}", "f1": f1s[i], "format_error": False} for i in reversed(range(50))])
    lines(old, [{"item_id": f"q{i:02d}", "f1_select": [0, 0.4, 0.5, 0.8][i % 4]} for i in range(50)])
    assert judge(machine.root, M1) == {"n": 50, "f1": 0.54, "f1_qwen": 0.416, "diff": 0.124, "low": 0.004, "high": 0.248,
                                       "format_error": 0, "passed": True}
    lines(new, [{"item_id": "q00", "f1": f1s[0], "format_error": True}])   # 형식 오류가 하나라도 있으면 떨어진다
    assert judge(machine.root, M1)["passed"] is False
    lines(new, [{"item_id": "another", "f1": 1, "format_error": False}])
    with pytest.raises(ValueError):
        judge(machine.root, M1)


@pytest.mark.parametrize("gain, passed", [(0.019, False), (0.021, True)])
def test_the_gain_must_be_two_points(machine, gain, passed):
    lines(machine.root / "data/gemma1" / f"compare.{M1}.jsonl",
          [{"item_id": str(i), "f1": 0.5 + gain, "format_error": False} for i in range(50)])
    lines(machine.root / "data/exam_pick/tune.v2.rows.jsonl", [{"item_id": str(i), "f1_select": 0.5} for i in range(50)])
    assert judge(machine.root, M1)["passed"] is passed


# ---- 리눅스 프로세스


def process(proc, pid, group, *args):
    (proc / str(pid)).mkdir(parents=True)
    (proc / str(pid) / "cmdline").write_bytes(b"\0".join(a.encode() for a in args) + b"\0")
    (proc / str(pid) / "stat").write_text(f"{pid} (ba) sh) S 1 {group} {group} 0 -1")


def test_a_training_process_is_found_by_its_script_and_folder(tmp_path):
    server = Server(tmp_path)
    server.proc, w = tmp_path / "proc", tmp_path.as_posix()
    process(server.proc, 10, 10, "bash", f"{w}/repo9/finetune/server/run.sh", "--inside", "alone", "py", f"{w}/d", f"{w}/m", f"{w}/out/gemma1", "9")
    process(server.proc, 11, 10, f"{w}/env/bin/python", f"{w}/repo9/finetune/server/../train.py", "train", "--out", f"{w}/out/gemma1")
    process(server.proc, 12, 12, "tail", "-f", f"{w}/out/gemma-lr1e4/console.log")
    process(server.proc, 13, 13, "vim", f"{w}/out/gemma-lr1e4")   # 번호를 물려받은 남의 프로그램
    process(server.proc, 15, 15, "bash", "/other/repo9/finetune/server/run.sh", "/other/out/gemma-lr1e4")   # 다른 폴더의 같은 이름 학습
    (server.proc / "self").mkdir()
    (server.proc / "14").mkdir()   # 읽는 사이에 끝난 것
    assert server.groups("gemma1") == {10}
    assert server.groups("gemma-lr1e4") == set()


def test_only_our_own_ollama_is_found(tmp_path):
    server = Server(tmp_path)
    server.proc = tmp_path / "proc"
    process(server.proc, 20, 20, str(tmp_path / "ollama/bin/ollama"), "serve")
    process(server.proc, 21, 21, "/usr/local/bin/ollama", "serve")   # 다른 사람 것
    process(server.proc, 22, 22, str(tmp_path / "ollama/bin/ollama"), "create", "ft-x")
    assert server.ollama_groups() == {20}


def test_stop_signals_go_to_the_groups_of_the_run_or_the_work_only(tmp_path, monkeypatch):
    server, sent = Server(tmp_path), []
    monkeypatch.setattr(os, "killpg", lambda group, number: sent.append((group, number)), raising=False)
    server.proc, w = tmp_path / "proc", tmp_path.as_posix()
    process(server.proc, 10, 10, "bash", f"{w}/run.sh", f"{w}/out/gemma1")
    process(server.proc, 30, 30, "bash", f"{w}/repo10/finetune/server/work.sh", "dev", M1, "300")
    process(server.proc, 31, 30, f"{w}/env-gen/bin/python", "-m", "finetune.pick", "score")
    process(server.proc, 40, 40, f"{w}/env/bin/python", f"{w}/repo10/finetune/auto.py", "tick")   # 자기 자신은 끄지 않는다
    process(server.proc, 60, 60, "bash", "/other/run.sh", "/other/out/gemma1")   # 다른 폴더의 것은 이름이 같아도 끄지 않는다
    process(server.proc, 61, 61, "bash", "/other/repo10/finetune/server/work.sh", "dev", M1, "300")
    server.stop_training(MAIN)
    assert sent == [(10, signal.SIGTERM)]
    server.stop_work()
    assert sent[1:] == [(30, signal.SIGTERM)]
    process(server.proc, 50, 50, f"{w}/env/bin/python", f"{w}/repo10/finetune/auto.py", "judge", M1)
    server.stop_work()
    assert sorted(sent[2:]) == [(30, signal.SIGTERM), (50, signal.SIGTERM)]

    def gone(*_):   # 찾은 뒤 신호를 보내기 전에 끝났다
        raise ProcessLookupError
    monkeypatch.setattr(os, "killpg", gone, raising=False)
    server.stop_training(MAIN)


def test_only_one_holds_the_lock(tmp_path):
    first = take_lock(tmp_path / "lock")
    assert first and take_lock(tmp_path / "lock") is None
    first.close()
    again = take_lock(tmp_path / "lock")
    assert again
    again.close()


def test_a_lock_that_is_only_being_looked_at_is_waited_for(tmp_path):
    server = Server(tmp_path)
    looking = take_lock(server.work_lock)
    server.sleep = lambda seconds: looking.close()   # report가 도는지 보느라 잠깐 잡았다
    server.take_work_lock().close()
    old = take_lock(server.work_lock)
    server.sleep = lambda seconds: None
    with pytest.raises(RuntimeError):
        server.take_work_lock()
    old.close()


def test_the_old_scoring_script_keeps_ours_from_starting(tmp_path):
    (tmp_path / "logs").mkdir()
    server = Server(tmp_path)
    assert not server.working()
    old = take_lock(tmp_path / "logs" / "g2.lock")   # g2.sh가 잡는 잠금
    assert server.working()
    old.close()


def test_models_are_unloaded_from_the_gpu(tmp_path):
    seen = []

    class Ollama(BaseHTTPRequestHandler):
        def do_GET(self):
            self.reply({"models": [{"name": "ft-a:latest"}]})

        def do_POST(self):
            seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.reply({})

        def reply(self, value):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(value).encode())

        def log_message(self, *_):
            pass

    fake = HTTPServer(("127.0.0.1", 0), Ollama)
    threading.Thread(target=fake.serve_forever, daemon=True).start()
    server = Server(tmp_path)
    server.ollama = f"http://127.0.0.1:{fake.server_port}"
    server.unload()
    fake.shutdown()
    fake.server_close()
    assert seen == [{"model": "ft-a:latest", "keep_alive": 0}]
    server.unload()   # 꺼져 있으면 내릴 것도 없다


# ---- 처음부터 끝까지


class Life:
    """켜진 학습을 tick 사이마다 20스텝씩 돌린다. 밤에 꺼지면 다음 날 아침 9시에 새로 켜진 서버에서 잇는다."""

    def __init__(self, machine, id_losses, scores=None, qwen=0.60, losses=None):
        self.machine, self.id_losses, self.losses, self.nights = machine, id_losses, losses or {}, 0
        write(machine.root / "scores.json", scores or SCORES)
        lines(machine.root / "data/exam_pick/tune.v2.rows.jsonl", [{"item_id": f"secret-{i}", "f1_select": qwen} for i in range(286)])

    def going(self, name=MAIN, step=140):
        """이 도구가 생기기 전에 켜져서 돌고 있던 학습."""
        self.machine.out(name).mkdir(parents=True)
        (self.machine.out(name) / "alive").touch()
        self.grow(name, step)

    def grow(self, name, steps=20):
        out = self.machine.out(name)
        if not (out / "preflight.json").exists():
            preflight(out)
        run = next(r for r in read_state(self.machine).runs if r.name == name)
        for step in range(run.saved + 1 if run.saved >= run.step else run.step + 1, min(run.step + steps, 719) + 1):
            lines(out / "log.jsonl", [{"step": step, "loss": self.losses.get(name, 0.3), "seconds": 36.0}])
            if step % 60 == 0 or step == 719:
                checkpoint(out, step)
                lines(out / "eval.jsonl", [{"step": step, "loss": 0.3, "id_loss": self.id_losses[name], "items": 100, "seconds": 90}])
            if step == 719:
                lines(out / "log.jsonl", [{"event": "done", "step": 719, "hours": 7}])
                finish_files(out)
                (out / "alive").unlink()

    def play(self, ticks=300, until=None):
        """모두 끝나거나 until이 참이 될 때까지. 학습은 한 번에 하나만, 밤에는 하나도 돌지 않아야 한다."""
        for _ in range(ticks):
            code = tick(self.machine)
            alive = [r.name for r in read_state(self.machine).runs if r.alive]
            assert len(alive) <= 1
            if until and until():
                return
            if code == QUIT:
                assert not alive
                if self.machine.events("finish"):
                    return
                self.nights += 1
                self.machine.clock += 11.2 * HOUR
                self.machine.booted += "+"
                continue
            for name in alive:
                self.grow(name)
            self.machine.clock += 720 if alive else 60
        raise AssertionError("끝나지 않았다")


SCORES = {f"dev {M1}": 0.66, f"compare {M1}": 0.65, f"dev {ZERO}": 0.60, f"compare {ZERO}": 0.61,
          f"dev {M_HIGH}": 0.68, f"compare {M_HIGH}": 0.69, f"dev {M_LOW}": 0.62, f"compare {M_LOW}": 0.60}


def test_the_whole_chain_runs_without_a_person(machine):
    life = Life(machine, {MAIN: 0.30, HIGH: 0.28, LOW: 0.29})
    life.going()
    before = {p: p.stat().st_mtime_ns for p in machine.out(MAIN).rglob("*")}
    tick(machine)
    assert {p: p.stat().st_mtime_ns for p in machine.out(MAIN).rglob("*")} == before   # 도는 학습의 폴더는 건드리지 않는다
    life.play()

    assert life.nights >= 1
    starts = machine.starts()
    order = [s["name"] for i, s in enumerate(starts) if i == 0 or starts[i - 1]["name"] != s["name"]]
    assert order == [MAIN, HIGH, LOW, HIGH]   # 본 학습은 밤을 지나 이어 켠 것이다
    assert len([e for e in machine.events("night") if e["name"]]) == len(starts) - 3
    rates = {MAIN: "5e-5", HIGH: "1e-4", LOW: "2.5e-5"}
    for s in starts:
        assert (s["data"], s["model"], s["rest"]) == ("pick-300", "gemma-4-12B-it", ["--min-free-gb", "27"])
        assert {k: v for k, v in s["env"].items() if k != "FT_ENV"} == {
            "FT_FAMILY": "gemma", "FT_MAX_EPOCHS": "1", "FT_LR": rates[s["name"]], "FT_SAVES": "12", "CUDA_VISIBLE_DEVICES": "0"}
    assert machine.did.count("unload") == len(starts)   # 학습을 켤 때마다 먼저 모델을 내린다
    assert machine.did.count("ollama down") == life.nights
    assert machine.works() == [f"convert {M1}", f"dev {M1}", f"compare {M1}", f"dev {ZERO}", f"compare {ZERO}",
                               f"convert {M_HIGH}", f"dev {M_HIGH}", f"compare {M_HIGH}"]
    assert [e["name"] for e in machine.events("choose", "finish")] == [HIGH, M_HIGH]
    assert not machine.events("fail", "drop", "skip", "collapse", "power")

    before = (machine.auto / "events.jsonl").read_bytes()
    assert tick(machine) == QUIT
    assert (machine.auto / "events.jsonl").read_bytes() == before


def test_the_records_hold_numbers_only_and_the_table_shows_them(machine):
    life = Life(machine, {MAIN: 0.30, HIGH: 0.28, LOW: 0.29})
    already_finished(machine)
    life.play()
    page = (machine.auto / "RUNS.md").read_text(encoding="utf-8")
    assert "secret" not in page + (machine.auto / "events.jsonl").read_text(encoding="utf-8")
    assert f"모두 끝. 쓸 모델: {M_HIGH}" in page.split("\n## ")[0]
    for shown in ("| gemma-lr1e4 | 1e-4 |", "| 180 | 0.3000 | 0.2800 | 0.2900 |", "0.6900", "3407", "끝까지 이어 학습할 것: gemma-lr1e4"):
        assert shown in page, shown


def test_the_top_of_the_table_says_what_is_left(machine):
    life = Life(machine, {MAIN: 0.30, HIGH: 0.28, LOW: 0.29})
    life.going(step=143)
    tick(machine)
    top = (machine.auto / "RUNS.md").read_text(encoding="utf-8").split("\n## ")[0]
    assert "gemma1 학습 중 (143/719스텝)" in top and "gemma-lr25e6" in top


# 처음 켜졌을 때 본 학습이나 채점이 벌써 끝나 있는 경우


def already_finished(machine, *scored):
    """옛 스크립트(g1.sh, g2.sh)가 끝내 둔 것. 이 도구의 기록은 하나도 없다."""
    out = machine.out(MAIN)
    preflight(out)
    lines(out / "log.jsonl", [{"step": s, "loss": 0.3, "seconds": 20.0} for s in range(1, 720)] + [{"event": "done", "step": 719, "hours": 4}])
    lines(out / "eval.jsonl", [{"step": s, "loss": 0.3, "id_loss": 0.30, "seconds": 90} for s in (60, 78, 120, 180, 719)])
    checkpoint(out, 660)
    checkpoint(out, 719)
    finish_files(out)
    for name in scored:
        kind, model = name.split()
        write(machine.logs / f"score_{kind}_{model}.json", {"n": 286, "f1": SCORES[name], "picked": 2.5, "format_error": 0, "seconds": 1.0})
        lines(machine.root / "data/gemma1" / f"{kind}.{model}.jsonl",
              [{"item_id": f"secret-{i}", "f1": SCORES[name], "format_error": False} for i in range(286)])


def test_the_first_tick_after_the_main_run_has_ended_goes_on_to_the_conversion(machine):
    life = Life(machine, {MAIN: 0.30, HIGH: 0.31, LOW: 0.32})
    already_finished(machine)
    life.play(until=machine.starts)
    assert machine.works() == [f"convert {M1}", f"dev {M1}", f"compare {M1}", f"dev {ZERO}", f"compare {ZERO}"]
    assert [s["name"] for s in machine.starts()] == [HIGH]
    assert [e["best_step"] for e in machine.events("done") if e["name"] == MAIN] == [660]


def test_the_first_tick_after_half_of_the_scoring_does_only_the_rest(machine):
    life = Life(machine, {MAIN: 0.30, HIGH: 0.31, LOW: 0.32})
    already_finished(machine, f"compare {M1}")   # g2.sh는 비교용부터 채점했다
    life.play(until=machine.starts)
    assert machine.works() == [f"convert {M1}", f"dev {M1}", f"dev {ZERO}", f"compare {ZERO}"]


def test_the_first_tick_after_everything_was_scored_starts_the_comparison(machine):
    life = Life(machine, {MAIN: 0.30, HIGH: 0.31, LOW: 0.32})
    already_finished(machine, f"compare {M1}", f"dev {M1}", f"compare {ZERO}", f"dev {ZERO}")
    life.play()
    assert machine.works() == [f"convert {M1}"]   # work.sh는 벌써 올라간 모델이면 표시만 남긴다
    assert [s["name"] for s in machine.starts()][0] == HIGH
    finish, = machine.events("finish")
    assert finish["name"] == M1 and "+0.0500" in finish["why"]


# 여러 가지 사고


def test_a_collapse_is_stopped_and_the_chain_goes_on(machine):
    life = Life(machine, {MAIN: 0.35, HIGH: 0.10, LOW: 0.33}, losses={MAIN: 0.45})
    life.going()
    life.play()
    assert {s["name"] for s in machine.starts()} == {LOW}
    assert [e["name"] for e in machine.events("skip")] == [HIGH]
    assert [e["name"] for e in machine.events("collapse")] == [MAIN]
    assert f"convert {M1}" not in machine.works()
    assert [e["name"] for e in machine.events("finish")] == ["Qwen 2차"]   # 0.60은 Qwen과 같다


def test_a_run_that_dies_is_started_again_and_dropped_after_five_times_at_the_same_place(machine):
    life = Life(machine, {MAIN: 0.30, HIGH: 0.28, LOW: 0.32})
    already_finished(machine)
    life.play(until=machine.starts)
    for _ in range(40):   # gemma-lr1e4가 켜지자마자 죽는다
        (machine.out(HIGH) / "alive").unlink(missing_ok=True)
        machine.clock += 60
        tick(machine)
        if machine.events("drop"):
            break
    assert [s["name"] for s in machine.starts()][:6] == [HIGH] * 5 + [LOW]
    assert [e["name"] for e in machine.events("drop")] == [HIGH]
    life.play()


def test_a_start_that_is_refused_counts_as_a_failure(machine):
    (machine.root / "refuse").touch()
    tick(machine)
    assert [(e["event"], e["name"]) for e in machine.events()] == [("fail", MAIN)]


def test_training_waits_until_the_gpu_has_room(machine):
    machine.free = 20.0
    for _ in range(3):
        tick(machine)
        machine.clock += 60
    assert machine.starts() == [] and [e["event"] for e in machine.events()] == ["wait"]
    machine.free = 38.0
    tick(machine)
    assert [s["name"] for s in machine.starts()] == [MAIN]


def test_the_hours_given_are_the_hours_until_the_deadline(machine):
    machine.clock = kst("2026-12-31T09:00")
    tick(machine)
    assert machine.starts()[0]["hours"] == pytest.approx(6, abs=0.001)


@pytest.mark.parametrize("written, kept", [(kst("2026-12-26T15:00"), False), (kst("2026-12-31T15:00") + 20, True)])
def test_a_changed_deadline_replaces_the_one_run_sh_wrote(machine, written, kept):
    out = machine.out(MAIN)
    out.mkdir(parents=True)
    (out / "deadline").write_text(f"{written:.0f}\n")
    tick(machine)
    assert machine.starts() and (out / "deadline").exists() is kept


def test_a_tick_killed_right_after_starting_does_not_start_twice(machine, monkeypatch):
    def killed(*_):
        raise KeyboardInterrupt
    with monkeypatch.context() as patch:
        patch.setattr("finetune.auto.append_event", killed)
        with pytest.raises(KeyboardInterrupt):
            tick(machine)
    assert len(machine.starts()) == 1
    tick(machine)
    assert len(machine.starts()) == 1
    assert [e["event"] for e in machine.events()] == ["adopt"]


def test_two_ticks_at_once_do_the_work_once(machine, capsys):
    machine.logs.mkdir(parents=True)
    other = take_lock(machine.logs / "auto_tick.lock")
    assert tick(machine) == 0
    other.close()
    assert machine.starts() == [] and machine.events() == []
    assert len(capsys.readouterr().out.strip().splitlines()) == 1


def test_a_failed_scoring_is_seen_and_repeated(machine):
    life = Life(machine, {MAIN: 0.30, HIGH: 0.31, LOW: 0.32})
    already_finished(machine)
    (machine.root / "broken").touch()
    life.play(until=lambda: machine.events("fail"))
    (machine.root / "broken").unlink()
    life.play()
    assert machine.works()[:3] == [f"convert {M1}", f"convert {M1}", f"dev {M1}"]


def test_the_pause_file_stops_and_its_removal_goes_on(machine):
    life = Life(machine, {MAIN: 0.30, HIGH: 0.28, LOW: 0.29})
    life.going(step=143)
    machine.auto.mkdir(parents=True)
    (machine.auto / "pause").touch()
    for _ in range(3):
        tick(machine)
        machine.clock += 60
    assert not machine.groups(MAIN) and machine.starts() == []
    (machine.auto / "pause").unlink()
    tick(machine)
    assert [s["name"] for s in machine.starts()] == [MAIN]
    assert [e["event"] for e in machine.events() if e["event"] != "eval"] == ["pause", "adopt", "stop", "resume", "start"]


def test_the_night_stops_everything_once_and_says_so(machine):
    life = Life(machine, {MAIN: 0.30, HIGH: 0.28, LOW: 0.29})
    life.going(step=143)
    machine.clock = kst("2026-12-24T21:40")
    codes = []
    for _ in range(4):   # 멈추고, Ollama를 끄고, 그 뒤에 또 불려도 다시 적지 않는다
        codes.append(tick(machine))
        machine.clock += 60
    assert codes == [0, QUIT, QUIT, QUIT] and not machine.groups(MAIN)
    assert machine.did[0] == "ollama down"
    assert [e["event"] for e in machine.events() if e["event"] != "eval"] == ["adopt", "night", "sleep"]
    machine.clock, machine.booted = kst("2026-12-28T09:00"), "b2"   # 주말이 지나고 다시 켜졌다
    assert tick(machine) == 0
    assert machine.starts()[0]["name"] == MAIN
    assert [e["step"] for e in machine.events("start")] == [143]


def test_when_the_time_is_over_the_real_collect_makes_the_final_folder(machine, monkeypatch):
    out = machine.out(MAIN)
    preflight(out)
    lines(out / "log.jsonl", [{"step": s, "loss": 0.3, "seconds": 1} for s in range(1, 601)])
    for step, loss in ((540, 0.2), (600, 0.25)):
        checkpoint(out, step)
        lines(out / "eval.jsonl", [{"step": step, "loss": 0.3, "id_loss": loss, "seconds": 1}])
    monkeypatch.setattr("finetune.auto.DEADLINE", machine.clock + 0.1 * HOUR)
    tick(machine)
    assert json.loads((out / "final/summary.json").read_text())["best_step"] == 540
    tick(machine)
    assert [e["event"] for e in machine.events() if e["name"] == MAIN and e["event"] not in ("eval", "choose")] == ["collect", "done"]
    assert machine.starts() == []


def test_the_report_changes_nothing(machine, capsys):
    life = Life(machine, {MAIN: 0.30})
    life.going(step=1)
    report(machine)
    assert capsys.readouterr().out.splitlines()[0] == "gemma1 학습 중 (1/719스텝)"
    assert not machine.auto.exists()


# ---- server/work.sh와 server/auto.sh

SCRIPTS = Path(__file__).parents[2] / "finetune" / "server"
SH = "#!/usr/bin/env bash\n"
TOOLS = {
    # 올라온 모델은 models 파일에 한 줄씩 있다
    "ollama/bin/ollama": SH + """
case $1 in
    list) echo "NAME ID SIZE"; cat "$FINSAFE/models-here" 2>/dev/null || true;;
    rm) echo "rm $2" >> "$FINSAFE/calls"; sed -i "/^$2:latest/d" "$FINSAFE/models-here";;
esac
""",
    # merge.py와 채점을 대신한다. broken 파일이 있으면 실패한다
    "env/bin/python": SH + """
[ "$(basename "$1")" = auto.py ] && { echo "$2" >> "$FINSAFE/calls"
    [ "$2" = report ] && { echo 상태; echo 표; exit 0; }
    code=$(head -n 1 "$FINSAFE/codes"); sed -i 1d "$FINSAFE/codes"; [ ! -e "$FINSAFE/end" ] || code=10; echo "tick ${code:-0}"; exit "${code:-0}"; }
echo "merge CUDA=[$CUDA_VISIBLE_DEVICES] $FT_FAMILY" >> "$FINSAFE/calls"
while [ "$1" != --out ]; do shift; done
[ -z "$(ls -A "$2" 2>/dev/null)" ] || exit 1
mkdir -p "$2"
[ ! -e "$FINSAFE/broken" ] || exit 1
echo '{}' > "$2/merge_report.json"
""",
    "env-gen/bin/python": SH + """
echo "score $*" >> "$FINSAFE/calls"
echo '{"f1": 0.6}'
[ ! -e "$FINSAFE/broken" ] || exit 1
""",
    "repo10/finetune/export.sh": SH + """
echo "export $2 [$CONVERT_FLAGS] $MODELFILE_TEMPLATE" >> "$FINSAFE/calls"
[ -f "$1/merge_report.json" ] || exit 1
echo "$2:latest abc 7GB" >> "$FINSAFE/models-here"
[ ! -e "$FINSAFE/broken" ] || exit 1
""",
    "tools/setsid": FAKE_SETSID,
    # flock -n -o 잠금파일 명령...
    "tools/flock": SH + """
mkdir "$3.held" 2>/dev/null || exit 1
trap 'rmdir "$3.held"' EXIT
"${@:4}"
""",
}


class Shell:
    def __init__(self, root):
        self.root = root
        for name, text in TOOLS.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8", newline="\n")
            path.chmod(0o755)
        for name in ("work.sh", "auto.sh"):
            target = root / "repo10" / "finetune" / "server" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(SCRIPTS / name, target)
        (root / "logs" / "auto").mkdir(parents=True)
        (root / "activate.sh").write_text(
            f'export FINSAFE="{root.as_posix()}" FT_ENV="{root.as_posix()}/env"\nexport PATH="$(cd "{root.as_posix()}/tools" && pwd):$PATH"\n',
            encoding="utf-8", newline="\n")

    def run(self, script, *args, **env):
        command = f'source "{self.root.as_posix()}/activate.sh"; exec bash "$@"'
        done = subprocess.run([BASH, "-c", command, "run", f"{self.root.as_posix()}/repo10/finetune/server/{script}", *args],
                              capture_output=True, encoding="utf-8", timeout=60,
                              env={**os.environ, "FINSAFE_DIR": self.root.as_posix(), **env})
        return done.returncode, done.stdout

    def calls(self):
        path = self.root / "calls"
        return path.read_text(encoding="utf-8").splitlines() if path.exists() else []

    def forget(self):
        (self.root / "calls").unlink(missing_ok=True)


@pytest.fixture
def shell(tmp_path):
    if BASH is None:
        pytest.skip("bash가 없다")
    return Shell(tmp_path)


def test_a_conversion_merges_exports_and_leaves_a_mark(shell):
    code, _ = shell.run("work.sh", "convert", M1, "/adapter")
    assert code == 0
    assert shell.calls() == ["merge CUDA=[] gemma", f"export {M1} [] Modelfile.gemma"]
    assert read_state(Machine(shell.root)).results == {f"convert {M1}": {}}
    assert not (shell.root / "merge" / M1).exists()


def test_a_model_that_is_already_there_only_gets_the_mark(shell):
    (shell.root / "models-here").write_text(f"{M1}:latest abc 7GB\n", newline="\n")   # 옛 스크립트가 올려 두었다
    assert shell.run("work.sh", "convert", M1, "/adapter")[0] == 0
    assert shell.calls() == [] and (shell.root / f"logs/auto/convert_{M1}.json").exists()


def test_a_conversion_cut_after_the_upload_is_checked_again(shell):
    (shell.root / "broken").touch()
    (shell.root / f"merge/{M1}").mkdir(parents=True)
    (shell.root / f"merge/{M1}/merge_report.json").write_text("{}")
    assert shell.run("work.sh", "convert", M1, "/adapter")[0] != 0   # 모델은 올라갔지만 설정 확인에서 떨어졌다
    assert not (shell.root / f"logs/auto/convert_{M1}.json").exists()
    (shell.root / "broken").unlink()
    shell.forget()
    assert shell.run("work.sh", "convert", M1, "/adapter")[0] == 0
    assert shell.calls() == [f"rm {M1}", f"export {M1} [] Modelfile.gemma"]   # 합치기는 다시 하지 않는다


def test_a_half_merged_folder_is_merged_again(shell):
    write(shell.root / f"merge/{M1}/model-00001.safetensors", 0)
    assert shell.run("work.sh", "convert", M1, "/adapter")[0] == 0
    assert shell.calls()[0].startswith("merge")


def test_nothing_is_merged_while_ollama_is_off(shell):
    (shell.root / "ollama/bin/ollama").write_text(SH + "exit 1\n", newline="\n")
    assert shell.run("work.sh", "convert", M1, "/adapter")[0] != 0
    assert shell.calls() == []


def test_a_score_appears_only_when_the_scoring_ended_well(shell):
    path = shell.root / f"logs/score_dev_{M1}.json"
    (shell.root / "broken").touch()
    assert shell.run("work.sh", "dev", M1, "300")[0] != 0
    assert not path.exists()
    (shell.root / "broken").unlink()
    shell.forget()
    assert shell.run("work.sh", "dev", M1, "300")[0] == 0
    assert json.loads(path.read_text()) == {"f1": 0.6}
    words = shell.calls()[0].split()
    assert words[1:4] == ["-m", "finetune.pick", "score"]
    assert words[words.index("--items") + 1].endswith("/data/pick-300/dev.items.jsonl")
    assert words[words.index("--rows") + 1].endswith(f"/data/gemma1/dev.{M1}.jsonl")
    assert words[words.index("--model") + 1] == M1 and words[words.index("--limit") + 1] == "300"


def test_the_loop_ticks_until_everything_has_ended_and_only_one_runs(shell):
    log = shell.root / "logs/auto/loop.log"
    (shell.root / "codes").write_text("0\n1\n" + "0\n" * 500, newline="\n")   # 1: tick이 한 번 죽어도 이어 간다
    code, text = shell.run("auto.sh", TICK_SECONDS="0.3")
    assert (code, text.strip()) == (0, "상태") and "tick 10" not in log.read_text(encoding="utf-8")   # 끝나기를 기다리지 않는다
    until(lambda: log.read_text(encoding="utf-8").count("tick 0") == 2)
    assert shell.run("auto.sh", TICK_SECONDS="0.3")[0] == 0   # 두 번째는 상태만 알린다
    (shell.root / "end").touch()   # 두 번 켠 뒤에야 끝낸다
    until(lambda: "tick 10" in log.read_text(encoding="utf-8") and not (shell.root / "logs/auto_loop.lock.held").exists())
    assert shell.calls().count("report") == 2
    assert [line.split(" ", 2)[2] for line in log.read_text(encoding="utf-8").splitlines()] == ["tick 0", "tick 1", "tick 0", "tick 10"]


# ---- server/pull_records.ps1 (PC에서 기록을 가져온다)

# ssh.exe 대신 불린다. 받은 명령을 서버 폴더에서 bash로 진짜 돌린다. down 파일이 있으면 접속이 안 되고, cut 파일이 있으면 도중에 끊긴다
FAKE_SSH = r"""
import subprocess, sys
from pathlib import Path
here = Path(__file__).parent
(here / "ssh-arguments").write_text("\n".join(sys.argv[1:-1]))
if (here / "down").exists():
    sys.exit(255)
sent = subprocess.run(["BASH", "-c", sys.argv[-1]], stdout=subprocess.PIPE)
sys.stdout.buffer.write(sent.stdout[:len(sent.stdout) // 2] if (here / "cut").exists() else sent.stdout)
sys.exit(sent.returncode)
"""


@pytest.fixture
def pull(tmp_path):
    if os.name != "nt" or BASH is None:
        pytest.skip("윈도우에서만 쓴다")
    root, copies = tmp_path / "server", tmp_path / "copies"
    (tmp_path / "fake_ssh.py").write_text(FAKE_SSH.replace('"BASH"', repr(BASH)), encoding="utf-8")
    (tmp_path / "ssh.cmd").write_text(f'@"{sys.executable}" "{tmp_path / "fake_ssh.py"}" %*\n', encoding="utf-8")
    lines(root / "logs/auto/events.jsonl", [{"event": "start"}, {"event": "done"}])
    lines(root / "out/gemma1/log.jsonl", [{"step": 1}])
    write(root / "out/gemma1/final/summary.json", {"best_step": 1})
    (root / "out/gemma1/final/tune_answers.jsonl").write_text("문제의 글")
    write(root / f"logs/score_dev_{M1}.json", {"f1": 0.6})
    (root / f"logs/score_dev_{M1}.json.err").write_text("오류 글")
    (root / "logs/auto/pause").touch()

    def go():
        done = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(SCRIPTS / "pull_records.ps1"),
                               "-SshHost", "somewhere", "-Destination", str(copies), "-Folder", root.as_posix(),
                               "-Ssh", str(tmp_path / "ssh.cmd")], capture_output=True, timeout=60)
        return done.returncode
    go.root, go.copies, go.folder = root, copies, tmp_path
    return go


def test_records_without_any_text_are_copied(pull):
    assert pull() == 0
    found = sorted(p.relative_to(pull.copies).as_posix() for p in pull.copies.rglob("*") if p.is_file())
    assert found == ["logs/auto/events.jsonl", f"logs/score_dev_{M1}.json", "out/gemma1/final/summary.json", "out/gemma1/log.jsonl"]
    assert "BatchMode=yes" in (pull.folder / "ssh-arguments").read_text().split("\n")
    lines(pull.root / "logs/auto/events.jsonl", [{"event": "finish"}])
    assert pull() == 0
    assert len(read_evals(pull.copies / "logs/auto/events.jsonl")) == 3


@pytest.mark.parametrize("trouble", ["down", "cut"])
def test_good_copies_stay_when_the_connection_fails(pull, trouble):
    assert pull() == 0
    before = {p: p.read_bytes() for p in pull.copies.rglob("*") if p.is_file()}
    lines(pull.root / "logs/auto/events.jsonl", [{"event": "finish"}])
    (pull.folder / trouble).touch()
    assert pull() == 1
    assert {p: p.read_bytes() for p in pull.copies.rglob("*") if p.is_file()} == before


def test_a_record_that_became_shorter_does_not_replace_the_longer_copy(pull):
    assert pull() == 0
    (pull.root / "logs/auto/events.jsonl").write_text('{"event": "new"}\n')   # 서버의 기록이 지워지고 새로 시작했다
    assert pull() == 0
    kept = [read_evals(p) for p in sorted((pull.copies / "logs/auto").iterdir())]
    assert sorted(len(k) for k in kept) == [1, 2]
