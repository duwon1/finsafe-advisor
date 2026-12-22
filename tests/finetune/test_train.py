import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import types
from pathlib import Path

import numpy as np
import pytest

import finetune.train as train_module
from finetune.train import (
    CHECKPOINT_MARKER,
    SETTINGS,
    CheckFailed,
    answer_span,
    best_step,
    checkpoint_problem,
    collect_final,
    encode,
    finish_checkpoint,
    first_loss_problem,
    id_token_mask,
    is_out_of_memory,
    kernel_change,
    largest_block_error,
    last_complete_checkpoint,
    learning_rate,
    lora_problems,
    main,
    make_identity,
    plan_run,
    plan_steps,
    preflight_problem,
    read_data,
    relative_error,
    resume_mismatch,
    save_due,
    should_abort,
    step_items,
    too_long_problem,
)

TRAIN_PY = Path(__file__).parents[2] / "finetune" / "train.py"
END_ID = 1


class FakeTokenizer:
    """세 글자씩 한 토큰. 특수 표시는 통째로 한 토큰이고, 자동 특수 토큰(9)은 끄지 않으면 붙는다."""

    specials = {"<|im_end|>": END_ID, "<|im_start|>": 2}

    def __init__(self):
        self.vocab = {}

    def convert_tokens_to_ids(self, token):
        return self.specials.get(token)

    def __call__(self, text, add_special_tokens=True, return_offsets_mapping=False):
        ids, offsets = ([9], [(0, 0)]) if add_special_tokens else ([], [])
        for match in re.finditer(r"<\|im_(?:start|end)\|>|(?:(?!<\|im_)[\s\S]){1,3}", text):
            piece = match.group()
            ids.append(self.specials.get(piece) or self.vocab.setdefault(piece, 100 + len(self.vocab)))
            offsets.append(match.span())
        out = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offsets
        return out


# ---- 불러오기 ----


def test_import_needs_no_heavy_library_and_no_repo_package():
    code = ("import sys, finetune.train\n"
            "heavy = {'torch', 'unsloth', 'transformers', 'peft', 'bitsandbytes', 'agents', 'core', 'eval', 'rules'}\n"
            "assert not heavy & set(sys.modules), heavy & set(sys.modules)")
    subprocess.run([sys.executable, "-c", code], check=True, cwd=TRAIN_PY.parents[1])


def test_runs_as_a_single_file(tmp_path):
    copied = tmp_path / "train.py"
    copied.write_bytes(TRAIN_PY.read_bytes())
    done = subprocess.run([sys.executable, "-I", str(copied), "--help"], capture_output=True, cwd=tmp_path)
    assert done.returncode == 0
    assert b"preflight" in done.stdout


def test_settings_are_the_planned_values():
    assert SETTINGS == {
        "r": 16, "alpha": 16, "dropout": 0.0,
        "targets": ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj",
                    "gate_proj", "up_proj", "down_proj"],
        "learning_rate": 1e-4, "warmup_steps": 10, "weight_decay": 0.01, "optimizer": "adamw_8bit",
        "accumulation": 8, "seed": 3407, "max_tokens": 16384, "max_epochs": 2, "saves_per_epoch": 4,
        "max_grad_norm": 1.0, "id_weight": 1.0,
    }


# ---- 토큰 ----


def test_encode_trains_only_the_answer_and_its_end():
    tokenizer = FakeTokenizer()
    prompt, answer = "<|im_start|>질문입니다", "답이다요"   # 8글자, 4글자라 이어 붙이면 토큰 경계가 달라진다
    item = encode(tokenizer, prompt, answer)
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
    assert item["input_ids"] == prompt_ids + answer_ids + [END_ID]
    assert item["labels"] == [-100] * len(prompt_ids) + answer_ids + [END_ID]


def test_encode_does_not_merge_tokens_across_the_border():
    tokenizer = FakeTokenizer()
    joined = tokenizer("가나" + "다라", add_special_tokens=False)["input_ids"]
    assert encode(tokenizer, "가나", "다라")["input_ids"][:-1] != joined


def test_encode_adds_no_automatic_special_token():
    assert 9 not in encode(FakeTokenizer(), "질문", "답")["input_ids"]


def test_encode_stops_when_the_end_token_is_unknown():
    tokenizer = FakeTokenizer()
    tokenizer.specials = {}
    with pytest.raises(ValueError):
        encode(tokenizer, "질문", "답")


def test_answer_span_predicts_each_answer_token_from_the_one_before():
    item = {"input_ids": [5, 6, 7, 8, END_ID], "labels": [-100, -100, 7, 8, END_ID]}
    start, end = answer_span(item["labels"])
    assert (start, end) == (2, 5)
    # start-1 자리의 계산값이 start 자리의 토큰을 맞힌다
    assert item["input_ids"][start:end] == [7, 8, END_ID]


ANSWER = ('{\n  "recommendations": [\n    {\n      "product_id": "FUND-12",\n      "reasons": [\n'
          '        {"text": "말합니다. \\"product_id\\": \\"X-9\\" 라고", "quote": "인용"}\n      ]\n    },\n'
          '    {\n      "product_id": "B7",\n      "reasons": []\n    }\n  ]\n}')


def test_id_token_mask_covers_exactly_the_tokens_touching_a_value():
    tokenizer = FakeTokenizer()
    mask = id_token_mask(tokenizer, ANSWER)
    offsets = tokenizer(ANSWER, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    assert len(mask) == len(offsets)
    inside = set()
    for value in ("FUND-12", "B7"):
        at = ANSWER.index(f'"{value}"') + 1
        inside |= set(range(at, at + len(value)))
    assert mask == [any(i in inside for i in range(a, b)) for a, b in offsets]
    assert any(mask) and not all(mask)


def test_id_token_mask_ignores_an_id_written_inside_a_sentence():
    tokenizer = FakeTokenizer()
    only_text = '{"text": "\\"product_id\\": \\"X-9\\"", "quote": "product_id: X-9"}'
    assert not any(id_token_mask(tokenizer, only_text))


# ---- 걸음 수 ----


def test_plan_two_epochs_when_they_fit():
    # 한 바퀴 3,600,000토큰 / 2,000 = 0.5시간, 여유 1.2배면 0.6시간
    plan = plan_steps(80, 3_600_000, 2000, 1.2001)
    assert (plan["epochs"], plan["steps"], plan["steps_per_epoch"]) == (2, 20, 10)
    assert plan["hours"] == pytest.approx(1.2)


def test_plan_one_epoch_when_two_do_not_fit():
    assert plan_steps(80, 3_600_000, 2000, 1.19)["steps"] == 10


def test_plan_part_of_an_epoch_when_one_does_not_fit():
    plan = plan_steps(80, 3_600_000, 2000, 0.33)   # 0.6시간 중 0.33시간 = 5.5걸음
    assert plan["steps"] == 5
    assert plan["epochs"] == 0.5
    assert plan["hours"] <= 0.33


def test_plan_at_most_one_epoch_below_1000_tokens_per_second():
    assert plan_steps(80, 3_600_000, 999, 100)["steps"] == 10
    assert plan_steps(80, 3_600_000, 1000, 100)["steps"] == 20


def test_plan_counts_a_short_last_group_as_a_step():
    assert plan_steps(81, 3_600_000, 2000, 100)["steps_per_epoch"] == 11


@pytest.mark.parametrize("hours", [0, -1, 0.01])
def test_plan_gives_zero_steps_when_nothing_fits(hours):
    assert plan_steps(80, 3_600_000, 2000, hours)["steps"] == 0


def test_each_epoch_uses_every_item_once_in_a_different_order():
    first = [i for step in range(1, 4) for i in step_items(step, 20)]
    second = [i for step in range(4, 7) for i in step_items(step, 20)]
    assert sorted(first) == sorted(second) == list(range(20))
    assert first != second and first != list(range(20))
    assert [len(step_items(step, 20)) for step in (1, 2, 3, 4)] == [8, 8, 4, 8]


def test_step_items_do_not_depend_on_what_ran_before():
    code = "from finetune.train import step_items; print(step_items(5, 20))"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                          cwd=TRAIN_PY.parents[1])
    assert json.loads(done.stdout) == step_items(5, 20)


def test_save_due_every_quarter_epoch_and_at_the_end():
    assert [s for s in range(1, 21) if save_due(s, 10, 20)] == [3, 5, 8, 10, 13, 15, 18, 20]
    assert [s for s in range(1, 8) if save_due(s, 10, 7)] == [3, 5, 7]
    assert [s for s in range(1, 5) if save_due(s, 2, 4)] == [1, 2, 3, 4]


def test_learning_rate_warms_up_then_falls_in_a_line():
    rates = [learning_rate(step, 100) for step in range(1, 101)]
    assert rates[0] == pytest.approx(1e-5)
    assert rates[9] == pytest.approx(1e-4) == max(rates)
    falls = [a - b for a, b in zip(rates[9:], rates[10:])]
    assert falls == pytest.approx([falls[0]] * len(falls))
    assert 0 < rates[-1] < 2e-6


# ---- 멈출 때 ----


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_abort_on_a_loss_that_is_not_a_number(bad):
    assert should_abort([0.3, bad])


def test_abort_when_recent_losses_are_over_twice_the_first():
    assert should_abort([1.0] * 20 + [2.1] * 20)


def test_no_abort_at_exactly_twice_or_before_40_steps():
    assert should_abort([1.0] * 20 + [2.0] * 20) is None
    assert should_abort([1.0] * 20 + [9.0] * 19) is None
    assert should_abort([]) is None


def test_no_abort_when_the_loss_only_stays_flat():
    assert should_abort([0.3] * 400) is None


# ---- 저장본 ----


def make_checkpoint(out: Path, step: int, done: bool = True, identity: dict | None = None) -> Path:
    folder = out / "checkpoints" / f"step-{step:06d}"
    folder.mkdir(parents=True)
    (folder / "adapter_model.safetensors").write_bytes(b"x" * 100)
    if done:
        finish_checkpoint(folder, {"step": step, "identity": identity or {}})
    return folder


def test_last_checkpoint_is_the_last_finished_one(tmp_path):
    make_checkpoint(tmp_path, 9)
    newest = make_checkpoint(tmp_path, 100)
    make_checkpoint(tmp_path, 200, done=False)
    assert last_complete_checkpoint(tmp_path) == newest


def test_no_checkpoint(tmp_path):
    assert last_complete_checkpoint(tmp_path) is None
    make_checkpoint(tmp_path, 5, done=False)
    assert last_complete_checkpoint(tmp_path) is None


@pytest.mark.parametrize("text", ["", '{"step": 20', "[]"])
def test_half_written_marker_is_not_a_checkpoint(tmp_path, text):
    good = make_checkpoint(tmp_path, 10)
    (make_checkpoint(tmp_path, 20) / CHECKPOINT_MARKER).write_text(text, encoding="utf-8")
    assert last_complete_checkpoint(tmp_path) == good


def test_checkpoint_with_a_cut_or_missing_file_is_skipped(tmp_path):
    good = make_checkpoint(tmp_path, 10)
    (make_checkpoint(tmp_path, 20) / "adapter_model.safetensors").write_bytes(b"x" * 99)
    (make_checkpoint(tmp_path, 30) / "adapter_model.safetensors").unlink()
    assert last_complete_checkpoint(tmp_path) == good


def test_checkpoint_of_other_data_or_settings_is_refused(tmp_path):
    mine = make_identity({"train.sft.jsonl": "a"}, "9B", smoke=False)
    marker = json.loads(json.dumps({"step": 1, "identity": mine}))
    assert checkpoint_problem(marker, mine) is None
    for other in (make_identity({"train.sft.jsonl": "b"}, "9B", smoke=False),
                  make_identity({"train.sft.jsonl": "a"}, "0.8B", smoke=False),
                  make_identity({"train.sft.jsonl": "a"}, "9B", smoke=True),
                  {**mine, "settings": {**SETTINGS, "learning_rate": 2e-4}}):
        assert checkpoint_problem(marker, other)


def test_best_step_has_the_lowest_id_loss_among_kept_steps():
    evals = [{"step": 5, "id_loss": 0.5, "loss": 0.1}, {"step": 10, "id_loss": 0.2, "loss": 0.3},
             {"step": 15, "id_loss": 0.2, "loss": 0.2}, {"step": 20, "id_loss": 0.1, "loss": 0.2}]
    assert best_step(evals, {5, 10, 15}) == 10
    assert best_step(evals, set()) is None
    assert best_step([{"step": 5, "id_loss": float("nan"), "loss": 1.0}], {5}) is None


def test_resume_mismatch_compares_each_step():
    assert resume_mismatch([0.50, 0.40], [0.501, 0.402]) is None
    assert resume_mismatch([0.50, 0.40], [0.50, 0.60])
    assert resume_mismatch([0.50, 0.40], [0.50])
    assert resume_mismatch([0.50], [float("nan")])


# ---- LoRA가 붙은 곳 ----


LAYERS = ["linear_attention", "full_attention"]


def lora_names(layers=LAYERS):
    names = []
    for i, kind in enumerate(layers):
        mixer = ("self_attn", ["q_proj", "k_proj", "v_proj", "o_proj"]) if kind == "full_attention" else (
            "linear_attn", ["in_proj_qkv", "in_proj_z", "out_proj"])
        for part, leaves in (mixer, ("mlp", ["gate_proj", "up_proj", "down_proj"])):
            names += [f"base_model.model.model.language_model.layers.{i}.{part}.{leaf}.lora_{ab}.default.weight"
                      for leaf in leaves for ab in "AB"]
    return names


def test_lora_on_every_layer_is_fine():
    assert lora_problems(lora_names(), LAYERS) == []


def test_lora_missing_from_a_linear_layer_is_a_problem():
    names = [n for n in lora_names() if "linear_attn" not in n]
    assert lora_problems(names, LAYERS)


def test_lora_missing_one_piece_is_a_problem():
    assert lora_problems(lora_names()[1:], LAYERS)


def test_trainable_visual_or_base_weight_is_a_problem():
    visual = "base_model.model.model.visual.blocks.0.mlp.up_proj.lora_A.default.weight"
    base = "base_model.model.model.language_model.layers.0.input_layernorm.weight"
    assert any("visual" in p for p in lora_problems([*lora_names(), visual], LAYERS))
    assert lora_problems([*lora_names(), base], LAYERS)


# ---- 자료와 시작 조건 ----


def write_data(folder: Path) -> None:
    files = {}
    for name, n in (("train.sft.jsonl", 3), ("tune.sft.jsonl", 2)):
        # 줄 구분처럼 보이는 글자(U+2028)가 글 안에 있어도 한 줄이다
        rows = [{"item_id": f"{name}-{i}", "prompt": "질문\u2028입니다", "answer": "답"} for i in range(n)]
        body = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")
        (folder / name).write_bytes(body)
        files[name] = {"sha256": hashlib.sha256(body).hexdigest(), "n": n}
    (folder / "manifest.json").write_text(json.dumps({"files": files}), encoding="utf-8")


def test_read_data(tmp_path):
    write_data(tmp_path)
    rows, hashes = read_data(tmp_path)
    assert [len(rows[name]) for name in ("train.sft.jsonl", "tune.sft.jsonl")] == [3, 2]
    assert rows["tune.sft.jsonl"][0]["prompt"] == "질문\u2028입니다"
    assert hashes == {name: hashlib.sha256((tmp_path / name).read_bytes()).hexdigest() for name in rows}


def test_read_data_stops_on_changed_bytes_or_count(tmp_path):
    write_data(tmp_path)
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    manifest["files"]["tune.sft.jsonl"]["n"] = 5
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="tune.sft.jsonl"):
        read_data(tmp_path)
    write_data(tmp_path)
    with (tmp_path / "train.sft.jsonl").open("ab") as f:
        f.write(b"\n")
    with pytest.raises(ValueError, match="train.sft.jsonl"):
        read_data(tmp_path)


def test_preflight_problem(tmp_path):
    mine = make_identity({"train.sft.jsonl": "a"}, "9B", smoke=False)
    report = {"passed": True, "identity": mine}

    def problem(value):
        (tmp_path / "preflight.json").write_text(value, encoding="utf-8")
        return preflight_problem(tmp_path, mine)

    assert preflight_problem(tmp_path, mine)
    assert problem(json.dumps(report)) is None
    assert problem(json.dumps({**report, "passed": False}))
    assert problem(json.dumps({**report, "identity": make_identity({"train.sft.jsonl": "b"}, "9B", smoke=False)}))
    assert problem('{"passed": tr')


def test_train_does_not_start_without_preflight(tmp_path, capsys):
    data = tmp_path / "data"
    data.mkdir()
    write_data(data)
    code = main(["train", "--data", str(data), "--model", "없음", "--out", str(tmp_path / "out")])
    assert code == 1
    assert "사전 시험" in capsys.readouterr().out


def test_preflight_records_a_data_hash_failure(tmp_path, capsys):
    data, out = tmp_path / "data", tmp_path / "out"
    data.mkdir()
    write_data(data)
    (data / "train.sft.jsonl").write_bytes(b"{}\n")
    assert main(["preflight", "--data", str(data), "--model", "없음", "--out", str(out)]) == 1
    report = json.loads((out / "preflight.json").read_text(encoding="utf-8"))
    assert report["passed"] is False
    assert report["checks"]["data_hash"]["ok"] is False
    assert "실패" in capsys.readouterr().out


def test_old_pass_is_gone_when_preflight_stops_halfway(tmp_path, monkeypatch):
    data, out = tmp_path / "data", tmp_path / "out"
    data.mkdir()
    out.mkdir()
    write_data(data)
    (out / "preflight.json").write_text('{"passed": true}', encoding="utf-8")

    def killed(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(train_module.subprocess, "run", killed)
    with pytest.raises(KeyboardInterrupt):
        main(["preflight", "--data", str(data), "--model", "없음", "--out", str(out)])
    assert not (out / "preflight.json").exists()


CHECKS_PASSED = {
    "length": {"ok": True, "train": 80, "tune": 10, "train_tokens": 3_240_000, "tune_tokens": 360_000},
    "longest_item": {"ok": True, "eval_tokens_per_second": 8000},
    "speed": {"ok": True, "tokens_per_second": 2000},
}


def test_plan_run_keeps_time_for_measuring_and_finishing():
    # 한 바퀴: 학습 3,240,000 + 오차 4번 (1,440,000을 네 배 빠르게 = 360,000) = 3,600,000토큰, 여유까지 0.6시간
    # 마무리: 0.25시간 + 오차 한 번 360,000 / 8,000초 = 0.0125시간
    finish = 0.25 + 0.0125
    assert plan_run(CHECKS_PASSED, 0.6001 + finish)["steps"] == 10
    assert plan_run(CHECKS_PASSED, 0.5999 + finish)["steps"] == 9
    assert plan_run(CHECKS_PASSED, 1.2001 + finish)["steps"] == 20


def test_probe_results_become_one_report(tmp_path, monkeypatch):
    data, out = tmp_path / "data", tmp_path / "out"
    data.mkdir()
    write_data(data)
    commands = []

    def fake_run(command, **kwargs):
        name = command[2]
        commands.append(name)
        others = {check: {"ok": True} for check in ("gpu_memory", "fast_kernels", "lora_layers")}
        found = {**CHECKS_PASSED, **others} if name == "probe" else {"failed": {"detail": "이어 돈 오차가 다르다"}}
        (out / "preflight" / f"{name}.json").write_text(json.dumps(found), encoding="utf-8")
        return subprocess.CompletedProcess(command, 0 if name == "probe" else 1)

    monkeypatch.setattr(train_module.subprocess, "run", fake_run)
    assert main(["preflight", "--data", str(data), "--model", "모델", "--out", str(out)]) == 1
    report = json.loads((out / "preflight.json").read_text(encoding="utf-8"))
    assert commands == ["probe", "probe-resume"]
    assert [name for name, check in report["checks"].items() if not check["ok"]] == ["resume", "plan"]
    assert report["checks"]["resume"]["detail"] == "이어 돈 오차가 다르다"


# ---- 본 학습의 흐름 (GPU 계산만 가짜로 바꾼다) ----


class OutOfMemoryError(RuntimeError):
    """torch의 것과 이름이 같은 가짜."""


class FakeRun:
    """train의 GPU 계산 자리에 끼우는 가짜. 쓴 문항을 적어 두고, 정한 걸음에서 신호나 이상한 오차를 낸다."""

    def __init__(self, monkeypatch, tmp_path):
        self.data, self.out = tmp_path / "data", tmp_path / "out"
        self.data.mkdir()
        self.out.mkdir()
        write_data(self.data)
        self.items = [{"item_id": str(i), "input_ids": [0] * 1000} for i in range(80)]
        self.used, self.finals = [], []
        self.stop_at = self.bad_at = self.oom_at = None
        self.stop = None
        self.now, self.step_seconds, self.final_seconds = 0.0, 36.0, 0.0
        monkeypatch.setattr(train_module.time, "monotonic", lambda: self.now)
        self.rates, self.free_gb, self.load_error = [], 45.0, None
        self.memory_error, self.stop_while_loading, self.step_error = None, False, OutOfMemoryError()
        fake_torch = types.SimpleNamespace(cuda=types.SimpleNamespace(
            OutOfMemoryError=OutOfMemoryError, max_memory_reserved=lambda: 30 * 10**9))
        monkeypatch.setitem(sys.modules, "torch", fake_torch)
        replace = {
            "import_unsloth": lambda name: None, "free_gpu_gb": self.free_gpu_gb,
            "load_items": lambda *a: (None, self.items, self.items[:2], {}), "load_model": self.load_model,
            "make_optimizer": lambda model: types.SimpleNamespace(zero_grad=lambda set_to_none: None),
            "accumulate": self.accumulate, "update": self.update,
            "evaluate": lambda model, items, stop: {"loss": 0.5, "id_loss": 0.5},
            "save_checkpoint": self.save, "load_checkpoint": self.load,
            "write_final": self.write_final,
            "StopRequest": self.make_stop,
        }
        for name, value in replace.items():
            monkeypatch.setattr(train_module, name, value)
        rows, hashes = read_data(self.data)
        identity = make_identity(hashes, "모델", False)
        (self.out / "preflight.json").write_text(
            json.dumps({"passed": True, "identity": identity, "checks": CHECKS_PASSED}), encoding="utf-8")

    def make_stop(self):
        self.stop = {"asked": False}
        return lambda: self.stop["asked"]

    def free_gpu_gb(self):
        if self.memory_error:
            raise self.memory_error
        return self.free_gb

    def load_model(self, name):
        self.stop["asked"] = self.stop_while_loading
        if self.load_error:
            raise self.load_error

    def update(self, model, optimizer, lr):
        self.rates.append(lr)
        return 1.0

    def accumulate(self, model, group, stop):
        step = len(self.used) + 1
        if step == self.stop_at:
            self.stop["asked"] = True
            return None
        if step == self.oom_at:
            raise self.step_error
        self.used.append([item["item_id"] for item in group])
        self.now += self.step_seconds
        return float("nan") if step == self.bad_at else 0.3

    def save(self, model, optimizer, out, step, total_steps, losses, identity):
        folder = out / "checkpoints" / f"step-{step:06d}"
        if step in train_module.complete_checkpoints(out):
            return
        folder.mkdir(parents=True)
        (folder / "losses.json").write_text(json.dumps(losses), encoding="utf-8")
        finish_checkpoint(folder, {"step": step, "total_steps": total_steps, "identity": identity})

    def load(self, model, optimizer, folder):
        return json.loads((folder / "losses.json").read_text(encoding="utf-8"))

    def train(self, hours=10.0):
        return main(["train", "--data", str(self.data), "--model", "모델", "--out", str(self.out),
                     "--hours", str(hours)])

    def write_final(self, model, tokenizer, out, step, tune, stop):
        self.finals.append(step)
        self.final_stops = [stop()]
        self.now += self.final_seconds
        self.final_stops.append(stop())

    def saved(self):
        return sorted(train_module.complete_checkpoints(self.out))

    def lines(self, name):
        return [json.loads(line) for line in (self.out / name).read_text(encoding="utf-8").splitlines()]


@pytest.fixture
def fake(monkeypatch, tmp_path):
    return FakeRun(monkeypatch, tmp_path)


def test_train_runs_the_plan_and_measures_every_checkpoint(fake):
    assert fake.train() == 0
    assert len(fake.used) == 20
    assert fake.saved() == [3, 5, 8, 10, 13, 15, 18, 20]
    assert [e["step"] for e in fake.lines("eval.jsonl")] == fake.saved()
    assert [line["step"] for line in fake.lines("log.jsonl")] == [*range(1, 21), 20]
    assert fake.finals == [20]


def test_writing_answers_stops_when_the_time_is_up(fake):
    fake.final_seconds = 9.9 * 3600   # 학습에 0.2시간을 썼다
    assert fake.train(hours=10.0) == 0
    assert fake.final_stops == [False, True]


def test_a_stopped_run_saves_and_continues_with_the_same_items(fake):
    fake.stop_at = 7
    assert fake.train() == 3
    assert fake.saved() == [3, 5, 6]
    assert fake.finals == []
    fake.stop_at = None
    assert fake.train() == 0
    assert fake.used == [[str(i) for i in step_items(step, 80)] for step in range(1, 21)]
    assert fake.finals == [20]


def test_a_finished_run_started_again_only_collects(fake):
    fake.train()
    assert fake.train() == 0
    assert len(fake.used) == 20
    assert fake.finals == [20, 20]
    assert len(fake.lines("eval.jsonl")) == 8


def test_a_broken_loss_is_not_saved(fake):
    fake.bad_at = 7
    assert fake.train() == 1
    assert fake.saved() == [3, 5]
    assert fake.finals == [6]


def test_out_of_memory_saves_and_has_its_own_code(fake, capsys):
    fake.oom_at = 7
    assert fake.train() == 4
    assert fake.saved() == [3, 5, 6]
    assert fake.finals == []
    assert "메모리가 모자라" in capsys.readouterr().out


def test_out_of_memory_before_the_first_step_can_be_retried(fake):
    fake.oom_at = 1
    assert fake.train() == 4
    fake.oom_at = None
    fake.load_error = OutOfMemoryError()
    assert fake.train() == 4
    fake.load_error = None
    fake.free_gb = 41.9   # 다른 사람이 아직 쓰고 있다
    assert fake.train() == 4
    fake.free_gb = 42.0
    assert fake.train() == 0


CUDA_FULL = "CUDA error: Out of Memory\nCUDA kernel errors might be asynchronously reported"


@pytest.mark.parametrize(("error", "expected"), [
    (OutOfMemoryError("아무 말"), True), (RuntimeError(CUDA_FULL), True), (ValueError("cuda OUT OF MEMORY"), True),
    (RuntimeError("CUDA error: device-side assert triggered"), False)])
def test_out_of_memory_is_known_by_name_or_text(error, expected):
    assert is_out_of_memory(error) is expected


@pytest.mark.parametrize("where", ["memory_error", "load_error"])
def test_a_full_gpu_at_the_start_can_be_retried(fake, where):
    setattr(fake, where, RuntimeError(CUDA_FULL))
    assert fake.train() == 4


def test_a_full_gpu_during_a_step_saves_whatever_the_error_class(fake):
    fake.oom_at, fake.step_error = 7, RuntimeError(CUDA_FULL)
    assert fake.train() == 4
    assert fake.saved() == [3, 5, 6]


def test_another_error_during_a_step_is_raised(fake):
    fake.oom_at, fake.step_error = 7, RuntimeError("다른 문제")
    with pytest.raises(RuntimeError, match="다른 문제"):
        fake.train()


@pytest.mark.parametrize("error", [None, OutOfMemoryError(), RuntimeError(CUDA_FULL), RuntimeError("다른 문제")])
def test_a_stop_while_starting_is_never_retried(fake, error):
    fake.stop_while_loading, fake.load_error = True, error
    assert fake.train() == 3


def test_too_little_memory_after_a_stop_is_not_retried(fake, monkeypatch):
    fake.free_gb = 1.0
    monkeypatch.setattr(train_module, "import_unsloth", lambda name: fake.stop.update(asked=True))
    assert fake.train() == 3


def test_probe_reports_a_full_gpu_by_its_text(tmp_path, monkeypatch):
    (tmp_path / "preflight").mkdir()

    def full(args, checks, note):
        raise RuntimeError(CUDA_FULL)

    monkeypatch.setattr(train_module, "probe", full)
    assert main(["probe", "--data", "-", "--model", "-", "--out", str(tmp_path)]) == 1
    report = json.loads((tmp_path / "preflight" / "probe.json").read_text(encoding="utf-8"))
    assert "메모리" in report["failed"]["detail"]


def test_another_error_is_not_taken_for_out_of_memory(fake):
    fake.load_error = RuntimeError("다른 문제")
    with pytest.raises(RuntimeError, match="다른 문제"):
        fake.train()


def test_resume_keeps_the_plan_and_the_learning_rates(fake):
    fake.stop_at = 7
    fake.train(hours=10.0)
    fake.stop_at = None
    assert fake.train(hours=1.0) == 0   # 새로 세우면 한 바퀴도 안 되는 시간이다
    assert fake.rates == [learning_rate(step, 20) for step in range(1, 21)]


def test_resume_stops_by_the_new_hours_left(fake):
    fake.stop_at = 7
    fake.train(hours=10.0)
    fake.stop_at = None
    begun = fake.now
    assert fake.train(hours=0.35) == 0
    assert fake.now - begun <= (0.35 - 0.25) * 3600
    assert 6 < fake.saved()[-1] < 20


def test_logged_memory_is_in_billions_of_bytes(fake):
    fake.train()
    assert fake.lines("log.jsonl")[0]["peak_gb"] == 30.0


def test_time_limit_saves_measures_and_collects(fake):
    fake.step_seconds = 600   # 사전 시험 때보다 훨씬 느려졌다
    assert fake.train(hours=2.0) == 0
    assert fake.now / 3600 <= 2.0 - 0.25
    assert fake.saved()[-1] == len(fake.used) < 20
    assert fake.lines("eval.jsonl")[-1]["step"] == len(fake.used)
    assert fake.finals == [len(fake.used)]


def test_train_refuses_a_checkpoint_of_other_settings(fake, monkeypatch, capsys):
    fake.stop_at = 4
    fake.train()
    folder = last_complete_checkpoint(fake.out)
    marker = json.loads((folder / CHECKPOINT_MARKER).read_text(encoding="utf-8"))
    marker["identity"]["settings"]["learning_rate"] = 5e-4
    (folder / CHECKPOINT_MARKER).write_text(json.dumps(marker), encoding="utf-8")
    used = len(fake.used)
    assert fake.train() == 1
    assert len(fake.used) == used
    assert "settings" in capsys.readouterr().out


# ---- 사전 시험의 기준 ----


def test_block_error_finds_a_mistake_the_whole_norm_hides():
    exact = np.ones((1, 1000, 4))
    fast = exact.copy()
    fast[:, 960:] += 0.2   # 64로 나누어떨어지지 않는 마지막 40걸음
    assert relative_error(fast, exact) < 0.05
    assert largest_block_error(fast, exact) == pytest.approx(0.2)
    assert largest_block_error(exact, exact) == 0


def test_error_against_zero_is_not_hidden():
    zero = np.zeros((1, 64))
    assert relative_error(zero, zero) == 0
    assert relative_error(zero + 1, zero) == float("inf")


def test_kernel_changed_while_loading_the_model_is_a_problem():
    def fast(): ...

    def other(): ...

    assert kernel_change({"rule": fast}, {"rule": fast}) is None
    assert "other" in kernel_change({"rule": fast}, {"rule": other})


@pytest.mark.parametrize(("first", "loss", "id_loss", "ok"), [
    (3.0, 0.4, 0.2, True), (3.01, 0.4, 0.2, False), (float("nan"), 0.4, 0.2, False),
    (0.4, float("nan"), 0.2, False), (0.4, 0.4, float("inf"), False)])
def test_first_loss_and_evaluation_must_look_right(first, loss, id_loss, ok):
    assert (first_loss_problem(first, {"loss": loss, "id_loss": id_loss}) is None) is ok


def test_too_many_long_items_is_a_problem():
    assert too_long_problem(5, 100) is None
    assert too_long_problem(6, 100)


def test_failed_probe_names_the_check_that_failed(tmp_path, monkeypatch):
    out = tmp_path / "out"
    (out / "preflight").mkdir(parents=True)

    def bad_probe(args, checks, note):
        note("gpu_memory")
        note("fast_kernels")
        raise CheckFailed("바뀌었다", check="fast_kernels")

    monkeypatch.setattr(train_module, "probe", bad_probe)
    data = tmp_path / "data"
    data.mkdir()
    write_data(data)

    def run_here(command, **kwargs):
        return subprocess.CompletedProcess(command, main(command[2:]))

    monkeypatch.setattr(train_module.subprocess, "run", run_here)
    assert main(["preflight", "--data", str(data), "--model", "모델", "--out", str(out)]) == 1
    checks = json.loads((out / "preflight.json").read_text(encoding="utf-8"))["checks"]
    assert checks["gpu_memory"]["ok"] is True
    assert checks["fast_kernels"] == {"ok": False, "detail": "바뀌었다"}
    assert checks["length"]["ok"] is False


# ---- 모으기 ----


def test_collect_copies_the_best_and_the_last_without_a_model(tmp_path):
    for step in (5, 10, 15):
        folder = tmp_path / "checkpoints" / f"step-{step:06d}"
        folder.mkdir(parents=True)
        for name in ("adapter_config.json", "adapter_model.safetensors", "state.pt"):
            (folder / name).write_text(str(step), encoding="utf-8")
        finish_checkpoint(folder, {"step": step, "identity": {}})
    evals = [{"step": 5, "loss": 1.0, "id_loss": 0.3}, {"step": 10, "loss": 1.0, "id_loss": 0.1}]
    (tmp_path / "eval.jsonl").write_text("\n".join(map(json.dumps, evals)) + '\n{"step": 1', encoding="utf-8")
    assert main(["collect", "--data", "-", "--model", "-", "--out", str(tmp_path)]) == 0
    final = tmp_path / "final"
    assert (final / "best" / "adapter_model.safetensors").read_text() == "10"
    assert (final / "last" / "adapter_model.safetensors").read_text() == "15"
    assert not (final / "best" / "state.pt").exists()
    assert collect_final(tmp_path) == 10


def test_collect_without_a_checkpoint_fails(tmp_path):
    assert main(["collect", "--data", "-", "--model", "-", "--out", str(tmp_path)]) == 1


# ---- run.sh ----


def find_bash():
    """윈도우에서는 WSL의 bash가 아니라 Git의 bash를 쓴다."""
    if os.name != "nt":
        return shutil.which("bash")
    git = shutil.which("git")
    found = [folder / "bin" / "bash.exe" for folder in Path(git).parents] if git else []
    return next((str(path) for path in found if path.exists()), None)


BASH = find_bash()

# train.py 대신 불린다. 명령을 적고, codes 파일의 다음 줄을 종료 코드로 쓴다
FAKE_PYTHON = """#!/usr/bin/env bash
shift
echo "$*" >> "$FAKE/calls"
[ "$1" = preflight ] && { echo '{"passed": true}' > "$FAKE/out/preflight.json"; exit 0; }
[ "$1" = collect ] && exit 0
env | grep -E '^(TRITON_CACHE_DIR|XDG_CACHE_HOME|HF_HOME|TMPDIR)=' > "$FAKE/env-seen"
trap 'exit 3' TERM
code=$(head -n 1 "$FAKE/codes"); sed -i 1d "$FAKE/codes"
[ "$code" = hold ] && { /usr/bin/sleep 60 & wait; }
exit "${code:-0}"
"""
FAKE_TMUX = """#!/usr/bin/env bash
[ "$1" = has-session ] && exit 1
[ -z "${TMUX_FAILS:-}" ] || exit 1
[ ! -e "$FAKE/out/deadline" ] || echo 있음 > "$FAKE/deadline-before-start"
eval "${@: -1}"
echo "$?" > "$FAKE/exit"
"""
# late 파일이 생기면 두 시간 뒤의 시각을 말한다
FAKE_DATE = """#!/usr/bin/env bash
[ "$*" = +%s ] && [ -e "$FAKE/late" ] && { echo $(($(/usr/bin/date +%s) + 7000)); exit; }
exec /usr/bin/date "$@"
"""
FAKE_SLEEP = """#!/usr/bin/env bash
echo "sleep $1" >> "$FAKE/calls"
[ -z "${SLEEP_SIGNAL:-}" ] || { (/usr/bin/sleep 1; kill "-$SLEEP_SIGNAL" "$PPID") & exec /usr/bin/sleep 20; }
[ -z "${SLEEP_HOLD:-}" ] || exec /usr/bin/sleep 60
[ -z "${SLEEP_EATS:-}" ] || touch "$FAKE/late"
"""


# Git의 bash에는 setsid가 없다. 하는 일은 같다
FAKE_SETSID = """#!/usr/bin/env bash
exec perl -MPOSIX -e 'POSIX::setsid(); exec @ARGV' "$@"
"""
FAKE_DF = """#!/usr/bin/env bash
echo "Filesystem 1024-blocks Used Available Capacity Mounted"
echo "x 100 0 ${TMP_FREE_KB:-99999999} 1% /tmp"
"""


class Server:
    def __init__(self, folder: Path):
        self.folder, self.out = folder, folder / "out"
        for name in ("data", "model", "tools", "env/bin", "out"):
            (folder / name).mkdir(parents=True)
        for name, text in (("tools/tmux", FAKE_TMUX), ("tools/sleep", FAKE_SLEEP),
                           ("tools/setsid", FAKE_SETSID), ("tools/df", FAKE_DF),
                           ("tools/date", FAKE_DATE), ("env/bin/python", FAKE_PYTHON)):
            (folder / name).write_text(text, encoding="utf-8", newline="\n")
            (folder / name).chmod(0o755)

    def run(self, hours="2", codes=(), **env):
        (self.folder / "codes").write_text("".join(f"{code}\n" for code in codes), encoding="utf-8", newline="\n")
        (self.folder / "calls").write_text("", encoding="utf-8")
        script = TRAIN_PY.parent / "server" / "run.sh"
        command = 'export PATH="$(cd "$FAKE/tools" && pwd):$PATH"; exec bash "$@"'
        done = subprocess.run(
            [BASH, "-c", command, "run", script.as_posix(), *(f"{self.folder.as_posix()}/{n}" for n in
                                                             ("data", "model", "out")), hours, "--smoke"],
            capture_output=True, encoding="utf-8",
            env={name: value for name, value in {**os.environ, "FAKE": self.folder.as_posix(),
                                                 "FT_ENV": f"{self.folder.as_posix()}/env", **env}.items()
                 if value is not None})
        return done.returncode, done.stdout + done.stderr

    def calls(self):
        return [line.split()[0] for line in (self.folder / "calls").read_text(encoding="utf-8").splitlines()]

    def hours(self, command):
        for line in (self.folder / "calls").read_text(encoding="utf-8").splitlines():
            words = line.split()
            if words[0] == command:
                return float(words[words.index("--hours") + 1])

    def exit_code(self):
        return int((self.folder / "exit").read_text())


@pytest.fixture
def server(tmp_path):
    if BASH is None:
        pytest.skip("bash가 없다")
    return Server(tmp_path)


def assert_collect_command(server, text):
    """알려 준 명령을 그대로 붙여 넣으면 모으기가 돈다."""
    command = next(line.strip() for line in text.splitlines() if " collect " in line)
    before = server.calls()
    subprocess.run([BASH, "-c", command], check=True, env={**os.environ, "FAKE": server.folder.as_posix()})
    assert server.calls() == [*before, "collect"]
    assert (server.folder / "calls").read_text(encoding="utf-8").splitlines()[-1].endswith("/out")


def test_deadline_is_written_only_after_tmux_started(server):
    code, _ = server.run(TMUX_FAILS="1")
    assert code != 0
    assert not (server.out / "deadline").exists()
    code, text = server.run()
    assert code == 0, text
    assert not (server.folder / "deadline-before-start").exists()
    assert (server.out / "deadline").exists()


@pytest.mark.parametrize("name", ["INT", "TERM", "HUP"])
def test_a_stop_while_waiting_says_how_to_collect(server, name):
    started = time.monotonic()
    server.run(codes=[4, 0], SLEEP_SIGNAL=name)
    assert time.monotonic() - started < 15   # 기다림이 끝날 때까지 붙잡혀 있지 않는다
    assert server.calls() == ["preflight", "train", "sleep"]
    assert server.exit_code() == 3
    assert_collect_command(server, (server.out / "console.log").read_text(encoding="utf-8"))


def test_first_run_writes_the_end_of_the_slot(server):
    code, text = server.run(hours="2")
    assert code == 0, text
    assert int((server.out / "deadline").read_text()) == pytest.approx(time.time() + 7200, abs=30)
    assert server.calls() == ["preflight", "train"]
    assert server.hours("preflight") == pytest.approx(2, abs=0.02)
    assert server.hours("train") == pytest.approx(2, abs=0.02)
    assert "끝나는 시각" in text


def test_restart_keeps_the_end_and_ignores_the_new_hours(server):
    server.run(hours="2")
    end = int(time.time()) + 3600
    (server.out / "deadline").write_text(f"{end}\n")
    code, text = server.run(hours="7")
    assert code == 0, text
    assert int((server.out / "deadline").read_text()) == end
    assert server.calls() == ["train"]
    assert server.hours("train") == pytest.approx(1, abs=0.02)
    assert "무시" in text and "deadline" in text


def test_restart_near_the_end_is_refused(server):
    (server.out / "deadline").write_text(f"{int(time.time()) + 1000}\n")   # 0.28시간
    code, text = server.run()
    assert code == 1
    assert server.calls() == []
    assert "deadline" in text
    assert_collect_command(server, text)


@pytest.mark.parametrize("hours", ["0.2", "일곱", "-1", ""])
def test_wrong_hours_do_not_leave_a_deadline(server, hours):
    code, _ = server.run(hours=hours)
    assert code != 0
    assert not (server.out / "deadline").exists()


def test_broken_deadline_is_refused(server):
    (server.out / "deadline").write_text("")
    code, _ = server.run()
    assert code == 1
    assert server.calls() == []


def test_out_of_memory_is_retried_up_to_the_limit_then_collected(server):
    server.run(codes=[4, 4, 4, 4, 4], RETRIES="3")
    assert server.calls() == ["preflight", "train", *["sleep", "train"] * 3, "collect"]
    assert "sleep 300" in (server.folder / "calls").read_text(encoding="utf-8")
    assert server.exit_code() == 4


def test_retry_that_works_ends_well(server):
    server.run(codes=[4, 0])
    assert server.calls() == ["preflight", "train", "sleep", "train"]
    assert server.exit_code() == 0


@pytest.mark.parametrize("code", [1, 3])
def test_other_endings_are_not_retried(server, code):
    server.run(codes=[code])
    assert server.calls() == ["preflight", "train"]
    assert server.exit_code() == code


def test_no_retry_when_the_time_is_over(server):
    server.run(codes=[4, 4], SLEEP_EATS="1")   # 기다리는 사이 끝나는 시각이 가까워졌다
    assert server.calls() == ["preflight", "train", "sleep", "collect"]


# ---- tmux가 없는 서버 ----


def until(done, seconds=30):
    end = time.monotonic() + seconds
    while not done():
        assert time.monotonic() < end, "기다리던 일이 일어나지 않았다"
        time.sleep(0.1)


class ServerWithoutTmux(Server):
    def __init__(self, folder):
        super().__init__(folder)
        (folder / "tools/tmux").unlink()

    @property
    def pid_file(self):
        return self.out / "run.pid"

    def console(self):
        path = self.out / "console.log"
        return path.read_text(encoding="utf-8") if path.exists() else ""

    def wait_for_end(self):
        until(lambda: "끝, 종료 코드" in self.console() and not self.pid_file.exists())

    def stop_as_told(self, text):
        command = next(line.split(":", 1)[1].strip() for line in text.splitlines() if "kill -TERM" in line)
        subprocess.run([BASH, "-c", command], check=True)


@pytest.fixture
def plain(tmp_path):
    if BASH is None or shutil.which("tmux"):
        pytest.skip("bash가 없거나 진짜 tmux가 있다")
    server = ServerWithoutTmux(tmp_path)
    yield server
    if server.pid_file.exists():
        subprocess.run([BASH, "-c", f"kill -KILL -- -$(cat {server.pid_file.as_posix()})"], capture_output=True)


def test_without_tmux_it_runs_in_its_own_session(plain):
    code, text = plain.run()
    assert code == 0, text
    assert "tail -f" in text and "tmux attach" not in text
    plain.wait_for_end()
    assert plain.calls() == ["preflight", "train"]
    assert plain.console().count("끝, 종료 코드 0") == 1   # 두 번 적히지 않는다
    assert (plain.out / "deadline").exists()


def test_without_tmux_a_second_start_is_refused_until_the_first_is_stopped(plain):
    code, text = plain.run(codes=["hold"])
    assert code == 0, text
    until(lambda: (plain.folder / "codes").read_text(encoding="utf-8") == "")   # 가짜 학습이 시작했다
    pid = plain.pid_file.read_text()
    again, refusal = plain.run()
    assert again == 1
    assert "이미 돌고 있다" in refusal and "kill -TERM" in refusal
    assert plain.pid_file.read_text() == pid
    plain.stop_as_told(text)
    plain.wait_for_end()
    assert "끝, 종료 코드 3" in plain.console()
    assert plain.run()[0] == 0
    until(lambda: "끝, 종료 코드 0" in plain.console())


def test_without_tmux_a_leftover_pid_file_does_not_block(plain):
    dead = subprocess.run([BASH, "-c", "/usr/bin/sleep 0 & echo $!; wait"], capture_output=True, text=True).stdout
    for left in (dead, "", "글자"):
        plain.pid_file.write_text(left, encoding="utf-8")
        code, text = plain.run()
        assert code == 0, text
        plain.wait_for_end()
        (plain.out / "console.log").unlink()


def test_without_tmux_a_stop_while_waiting_says_how_to_collect(plain):
    _, text = plain.run(codes=[4, 0], SLEEP_HOLD="1")
    until(lambda: plain.calls() == ["preflight", "train", "sleep"])
    plain.stop_as_told(text)
    until(lambda: not plain.pid_file.exists())
    assert plain.calls() == ["preflight", "train", "sleep"]
    assert_collect_command(plain, plain.console())


def test_with_tmux_no_pid_file_is_written(server):
    server.run()
    assert not (server.out / "run.pid").exists()


def seen(server):
    lines = (server.folder / "env-seen").read_text(encoding="utf-8").splitlines()
    return dict(line.split("=", 1) for line in lines)


CLEAN = dict.fromkeys(("TRITON_CACHE_DIR", "XDG_CACHE_HOME", "HF_HOME", "TMPDIR", "WORK_DIR"))   # None이면 지운다


def test_caches_go_under_the_output_folder(server):
    server.run(**CLEAN)
    found = seen(server)
    for name in ("TRITON_CACHE_DIR", "XDG_CACHE_HOME", "HF_HOME"):
        assert "/out/cache" in found[name], name
    assert not found.get("TMPDIR")


def test_caches_go_under_the_work_folder_when_given(server):
    (server.folder / "work").mkdir()
    server.run(**{**CLEAN, "WORK_DIR": f"{server.folder.as_posix()}/work", "TMP_FREE_KB": "1000"})
    found = seen(server)
    for name in ("TRITON_CACHE_DIR", "XDG_CACHE_HOME", "HF_HOME", "TMPDIR"):
        assert "/work/" in found[name], name
    assert next((server.folder / "work").rglob("tmp")).is_dir()


def test_environment_is_looked_for_in_the_work_folder(server):
    work = server.folder / "work"
    (work / "finetune-env").mkdir(parents=True)
    shutil.copytree(server.folder / "env" / "bin", work / "finetune-env" / "bin")
    code, text = server.run(FT_ENV=None, WORK_DIR=work.as_posix())
    assert code == 0, text
    assert server.calls() == ["preflight", "train"]


def test_hangup_stays_ignored_when_started_with_nohup(monkeypatch):
    installed = []
    fake = types.SimpleNamespace(SIGTERM=15, SIGINT=2, SIGHUP=1, SIG_IGN="무시",
                                 getsignal=lambda number: "무시", signal=lambda number, f: installed.append(number))
    monkeypatch.setattr(train_module, "signal", fake)
    train_module.StopRequest()
    assert sorted(installed) == [2, 15]   # 뒤에서 켜면 INT도 무시 상태로 시작하지만 멈춤 신호로 받는다
    fake.getsignal = lambda number: "기본"
    train_module.StopRequest()
    assert 1 in installed


# ---- setup.sh ----


FAKE_UV = """#!/usr/bin/env bash
echo "uv $1 $UV_CACHE_DIR $UV_PYTHON_INSTALL_DIR" >> "$FAKE/calls"
[ "$1" = venv ] || exit 0
mkdir -p "${@: -1}/bin"
for name in python hf; do
    printf '#!/usr/bin/env bash\necho "%s $HF_HOME" >> "$FAKE/calls"\n' "$name" > "${@: -1}/bin/$name"
    chmod +x "${@: -1}/bin/$name"
done
"""


def test_setup_keeps_every_large_path_in_the_work_folder(server):
    for name, text in (("uv", FAKE_UV), ("nvidia-smi", "#!/usr/bin/env bash\n")):
        (server.folder / "tools" / name).write_text(text, encoding="utf-8", newline="\n")
        (server.folder / "tools" / name).chmod(0o755)
    base = server.folder.as_posix()
    command = 'export PATH="$(cd "$FAKE/tools" && pwd):$PATH"; exec bash "$@"'
    env = {**os.environ, "FAKE": base, "WORK_DIR": f"{base}/work"}
    for name in ("FT_ENV", "UV_CACHE_DIR", "UV_PYTHON_INSTALL_DIR", "HF_HOME"):
        env.pop(name, None)
    script = (TRAIN_PY.parent / "server" / "setup.sh").as_posix()
    done = subprocess.run([BASH, "-c", command, "setup", script, "이름/모델", f"{base}/work/model"],
                          capture_output=True, encoding="utf-8", env=env)
    assert done.returncode == 0, done.stderr
    calls = (server.folder / "calls").read_text(encoding="utf-8").splitlines()
    assert [line.split()[0] for line in calls] == ["uv", "uv", "python", "hf"]
    paths = [word for line in calls for word in line.split() if "/" in word]
    assert len(paths) == 6 and all("/work/" in path for path in paths)
    assert (server.folder / "work" / "finetune-env" / "bin" / "python").exists()


def test_a_module_read_twice_is_not_a_changed_kernel(tmp_path):
    source = "def kernel(x):\n    return x + 1\n"

    def load(text, file):
        scope = {"__name__": "lib"}
        exec(compile(text, file, "exec"), scope)
        return scope["kernel"]

    first, again = load(source, "lib.py"), load(source, "lib.py")
    assert first is not again
    assert kernel_change({"k": first}, {"k": again}) is None
    assert "바뀌었다" in kernel_change({"k": first}, {"k": load(source.replace("+ 1", "+ 2"), "lib.py")})
    assert "바뀌었다" in kernel_change({"k": first}, {"k": load(source, "other.py")})


@pytest.mark.parametrize("file, same", [("site-packages/torch/_dynamo/eval_frame.py", True), ("other.py", False)])
def test_only_torchs_own_disable_wrapper_is_looked_through(file, same):
    def original(x):
        return x

    source = "def wrap(fn):\n    def _fn(*args):\n        return fn(*args)\n    return _fn\n"
    scope = {}
    exec(compile(source, file, "exec"), scope)
    assert (train_module.implementation_of(scope["wrap"](original)) is original) is same


# ---- 상품 번호 가중치와 바퀴 수 ----

class Losses:
    """torch 없이 오차 묶음의 셈만 보는 것. 기울기를 쌓은 값은 done에 모인다."""
    done: list[float] = []

    def __init__(self, values):
        self.values = [float(v) for v in values]

    def new_tensor(self, values):
        return Losses(values)

    def __mul__(self, other):
        return Losses(a * b for a, b in zip(self.values, other.values, strict=True))

    def __truediv__(self, number):
        return Losses(v / number for v in self.values)

    def sum(self):
        return Losses([sum(self.values)])

    def backward(self):
        Losses.done.append(self.item())

    def item(self):
        return self.values[0]


GROUP = [{"id_mask": [False, True, False], "values": [1.0, 2.0, 3.0]}, {"id_mask": [True, False], "values": [4.0, 9.0]}]


def accumulated(monkeypatch, weight):
    monkeypatch.setitem(SETTINGS, "id_weight", weight)
    monkeypatch.setattr(train_module, "answer_losses", lambda model, item: Losses(item["values"]))
    monkeypatch.setattr(Losses, "done", [])
    return train_module.accumulate(None, GROUP, lambda: False)


def test_token_weights():
    assert train_module.token_weights([False, True, False], 5.0) == [1.0, 5.0, 1.0]
    assert train_module.token_weights([False, True], 1.0) == [1.0, 1.0]


def test_weight_one_is_the_plain_mean_as_before(monkeypatch):
    assert accumulated(monkeypatch, 1.0) == pytest.approx(19 / 5)


def test_product_ids_count_more_when_weighted(monkeypatch):
    # (1 + 2*5 + 3 + 4*5 + 9) / (1 + 5 + 1 + 5 + 1)
    assert accumulated(monkeypatch, 5.0) == pytest.approx(43 / 13)
    assert sum(Losses.done) == pytest.approx(43 / 13)


@pytest.mark.parametrize("given,weight,epochs", [
    ({}, 1.0, 2), ({"FT_ID_WEIGHT": "5"}, 5.0, 2), ({"FT_MAX_EPOCHS": "1"}, 1.0, 1)])
def test_the_two_settings_come_from_the_environment(given, weight, epochs):
    env = {k: v for k, v in os.environ.items() if not k.startswith("FT_")} | given | {"PYTHONUTF8": "1"}
    code = "import json; from finetune.train import SETTINGS as s; print(json.dumps([s['id_weight'], s['max_epochs']]))"
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True,
                         cwd=Path(train_module.__file__).parents[1]).stdout
    assert json.loads(out) == [weight, epochs]


def test_a_run_with_another_weight_is_not_continued(monkeypatch):
    mine = make_identity({"train.sft.jsonl": "a"}, "9B", smoke=False)
    marker = json.loads(json.dumps({"step": 1, "identity": mine}))
    monkeypatch.setitem(SETTINGS, "id_weight", 5.0)
    assert checkpoint_problem(marker, make_identity({"train.sft.jsonl": "a"}, "9B", smoke=False))
