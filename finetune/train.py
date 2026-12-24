"""LoRA 학습: 사전 시험(preflight)을 통과해야 시작하고(train), 끊기면 같은 명령으로 이어 돈다.

서버에는 finetune 폴더와 자료만 옮긴다. 그래서 이 파일은 저장소의 다른 꾸러미를 부르지 않는다.
무거운 라이브러리는 함수 안에서 부른다. torch가 없는 환경에서도 위쪽의 순수 함수를 테스트하기 위해서다.
화면과 기록에는 숫자만 남긴다. 자료 글이 들어가는 결과는 final/tune_answers.jsonl 하나다.
"""
import argparse
import hashlib
import json
import math
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

# 모델 집안마다 다른 것. FT_FAMILY로 고르고, 정하지 않으면 지금까지 쓴 Qwen3.5다
FAMILIES = {
    # 앞의 넷은 self_attn(8층), 다음 셋은 linear_attn(24층), 마지막 셋은 모든 층의 mlp
    "qwen": {"answer_end": "<|im_end|>",
             "targets": ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj",
                         "gate_proj", "up_proj", "down_proj"]},
    # Gemma 4 12B는 48층이 모두 self_attn과 mlp다
    "gemma": {"answer_end": "<turn|>",
              "targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]},
}
FAMILY = os.environ.get("FT_FAMILY", "qwen")
ANSWER_END = FAMILIES[FAMILY]["answer_end"]
TRAIN_FILE, TUNE_FILE = "train.sft.jsonl", "tune.sft.jsonl"

SETTINGS = {
    "r": 16, "alpha": 16, "dropout": 0.0,
    "targets": FAMILIES[FAMILY]["targets"],
    "learning_rate": float(os.environ.get("FT_LR", 1e-4)), "warmup_steps": 10, "weight_decay": 0.01, "optimizer": "adamw_8bit",
    "accumulation": 8, "seed": 3407, "max_tokens": 16384,
    "max_epochs": int(os.environ.get("FT_MAX_EPOCHS", 2)), "saves_per_epoch": int(os.environ.get("FT_SAVES", 4)),
    "max_grad_norm": 1.0,
    # 상품 번호는 답 글자의 3%쯤이라 이유 문장에 묻힌다. 1보다 크면 그만큼 무겁게 배운다
    "id_weight": float(os.environ.get("FT_ID_WEIGHT", 1)),
}

TIME_MARGIN = 1.2
SLOW_TOKENS_PER_SECOND = 1000   # 이보다 느리면 한 바퀴만 돈다
FINISH_HOURS = 0.25             # 마지막 저장, 모으기, 5문항 답 쓰기에 남겨 두는 시간
ABORT_WINDOW = 20

RERUN = "run.sh를 같은 명령으로 켜면 이어 돈다. 끝나는 시각은 처음 정한 그대로다"

CHECKPOINT_MARKER = "COMPLETE.json"
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")

SMOKE_TRAIN, SMOKE_TUNE = 16, 5
FINAL_ANSWERS = 5
MAX_ANSWER_TOKENS = 1500        # 채점할 때의 num_predict와 같다
LOGIT_CHUNK = 512               # 답 512토큰씩 계산한다. 낱말이 24만 개라 한꺼번에 하면 수 GB가 든다
MLP_CHUNK = 3072

PROBE_STEPS, RESUME_STEPS = 5, 2
KERNEL_LIMIT = 0.05             # 빠른 도구와 기준 함수의 차이. 연습에서 잰 값을 보고 낮출 수 있다
KERNEL_LENGTHS = (1024, 1000)   # 이 도구는 64걸음씩 계산한다. 나누어떨어지는 길이와 아닌 길이
KERNEL_BLOCK = 64
FIRST_LOSS_LIMIT = 3.0          # 배우기 전 오차가 이보다 크면 모델을 잘못 불러온 것이다. 연습에서 확인한다
TOO_LONG_LIMIT = 0.05           # 길이 때문에 빠지는 학습 문항의 비율
GB = 10**9
CHECKS = {
    "gpu_memory": "빈 GPU 메모리",
    "fast_kernels": "빠른 계산 도구",
    "data_hash": "자료 해시",
    "length": "길이",
    "lora_layers": "LoRA가 붙은 층",
    "longest_item": "가장 긴 문항",
    "speed": "진짜 자료 5걸음",
    "resume": "저장하고 이어 돌기",
    "plan": "걸음 수",
}

# 메모리가 모자랄 때만 run.sh가 기다렸다가 다시 켠다
EXIT_OK, EXIT_FAILED, EXIT_INTERRUPTED, EXIT_MEMORY = 0, 1, 3, 4


# ---- 토큰 ----


def encode(tokenizer, prompt: str, answer: str) -> dict:
    """프롬프트와 답을 따로 토큰으로 바꿔 잇는다. 실제로 쓸 때도 프롬프트만 먼저 토큰이 되기 때문이다."""
    end = tokenizer.convert_tokens_to_ids(ANSWER_END)
    if end is None or tokenizer(ANSWER_END, add_special_tokens=False)["input_ids"] != [end]:
        raise ValueError(f"토크나이저가 {ANSWER_END}를 한 토큰으로 모른다")
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"] + [end]
    return {"input_ids": prompt_ids + answer_ids, "labels": [-100] * len(prompt_ids) + answer_ids}


def id_token_mask(tokenizer, answer: str) -> list[bool]:
    """답의 토큰마다 상품 번호 값에 걸쳤는지. 문장 속에 적힌 "product_id"는 따옴표가 \\"라 걸리지 않는다."""
    if answer.startswith('{"picks":'):   # 번호만 답하는 자료(finetune.pick)
        spans = [m.span() for m in re.finditer(r"\d+", answer)]
    else:
        spans = [m.span(1) for m in re.finditer(r'"product_id":\s*"([^"\\]+)"', answer)]
    offsets = tokenizer(answer, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    return [any(a < end and start < b for start, end in spans) for a, b in offsets]


def token_weights(id_mask: list[bool], id_weight: float) -> list[float]:
    """답 토큰마다의 무게. 상품 번호만 id_weight고 나머지는 1이다."""
    return [id_weight if is_id else 1.0 for is_id in id_mask]


def answer_span(labels: list[int]) -> tuple[int, int]:
    """답 토큰이 있는 자리 [시작, 끝). 시작 앞은 모두 프롬프트다."""
    start = next(i for i, label in enumerate(labels) if label != -100)
    return start, len(labels)


def build_items(tokenizer, rows: list[dict]) -> tuple[list[dict], int]:
    """토큰으로 바꾼 문항과, 너무 길어 뺀 문항 수. 자르지 않는다."""
    items, too_long, no_id = [], 0, 0
    for row in rows:
        item = encode(tokenizer, row["prompt"], row["answer"])
        if len(item["input_ids"]) > SETTINGS["max_tokens"]:
            too_long += 1
            continue
        mask = id_token_mask(tokenizer, row["answer"]) + [False]   # 끝 표시는 상품 번호가 아니다
        start, end = answer_span(item["labels"])
        if len(mask) != end - start:
            raise ValueError("상품 번호 표시와 답의 토큰 수가 다르다")
        no_id += not any(mask)
        items.append({**item, "id_mask": mask, "item_id": row["item_id"], "prompt_tokens": start})
    if no_id:
        raise ValueError(f"상품 번호를 찾지 못한 답이 {no_id}개 있다")
    return items, too_long


def token_count(items: list[dict]) -> int:
    return sum(len(item["input_ids"]) for item in items)


def smoke_items(train: list[dict], tune: list[dict]) -> tuple[list[dict], list[dict]]:
    """연습용 몇 개. 메모리도 보려고 가장 긴 문항을 꼭 넣는다."""
    longest = max(range(len(train)), key=lambda i: len(train[i]["input_ids"]))
    rest = [item for i, item in enumerate(train) if i != longest]
    return [train[longest], *rest[:SMOKE_TRAIN - 1]], tune[:SMOKE_TUNE]


# ---- 걸음 ----


def steps_per_epoch(n_items: int) -> int:
    return math.ceil(n_items / SETTINGS["accumulation"])


def plan_steps(n_items: int, tokens_per_epoch: float, tokens_per_second: float, hours_left: float) -> dict:
    """1.2배 여유를 두고 2바퀴, 1바퀴, 들어가는 만큼 중에서 고른다. 하나도 안 들어가면 steps가 0이다."""
    per_epoch = steps_per_epoch(n_items)
    epoch_hours = tokens_per_epoch / tokens_per_second / 3600 * TIME_MARGIN
    most = 1 if tokens_per_second < SLOW_TOKENS_PER_SECOND else SETTINGS["max_epochs"]
    fitting = [epochs for epochs in range(most, 0, -1) if epochs * epoch_hours <= hours_left]
    if fitting:
        steps = fitting[0] * per_epoch
    else:
        steps = max(0, math.floor(per_epoch * hours_left / epoch_hours))
    epochs = steps / per_epoch
    return {"epochs": epochs, "steps": steps, "steps_per_epoch": per_epoch, "hours": epochs * epoch_hours}


def finish_hours(checks: dict) -> float:
    """학습을 멈춘 뒤에 필요한 시간: 마지막 오차 재기 한 번과 마무리."""
    return FINISH_HOURS + checks["length"]["tune_tokens"] / checks["longest_item"]["eval_tokens_per_second"] / 3600


def plan_run(checks: dict, hours_left: float) -> dict:
    """사전 시험에서 잰 값으로 걸음 수를 정한다. 저장할 때마다 오차를 재는 시간도 한 바퀴에 넣는다."""
    speed = checks["speed"]["tokens_per_second"]
    eval_share = speed / checks["longest_item"]["eval_tokens_per_second"]
    length = checks["length"]
    per_epoch = length["train_tokens"] + SETTINGS["saves_per_epoch"] * length["tune_tokens"] * eval_share
    return plan_steps(length["train"], per_epoch, speed, hours_left - finish_hours(checks))


def step_items(step: int, n_items: int) -> list[int]:
    """step(1부터)에 쓸 문항 번호. 앞에서 무엇을 했는지와 상관없이 정해져서, 이어 돌아도 순서가 같다."""
    epoch, k = divmod(step - 1, steps_per_epoch(n_items))
    order = list(range(n_items))
    random.Random(f"{SETTINGS['seed']}-{epoch}").shuffle(order)
    size = SETTINGS["accumulation"]
    return order[k * size:(k + 1) * size]


def save_due(step: int, per_epoch: int, total_steps: int) -> bool:
    quarters = SETTINGS["saves_per_epoch"]
    return step == total_steps or step * quarters // per_epoch > (step - 1) * quarters // per_epoch


def learning_rate(step: int, total_steps: int) -> float:
    """처음 10걸음은 올리고 끝까지 일정하게 줄인다. 걸음 번호만으로 정해져 따로 저장할 상태가 없다."""
    warmup = SETTINGS["warmup_steps"]
    if step <= warmup:
        return SETTINGS["learning_rate"] * step / warmup
    return SETTINGS["learning_rate"] * (total_steps - step + 1) / (total_steps - warmup + 1)


def should_abort(losses: list[float]) -> str | None:
    if any(not math.isfinite(loss) for loss in losses):
        return "오차가 숫자가 아니다"
    if len(losses) >= 2 * ABORT_WINDOW:
        first = sum(losses[:ABORT_WINDOW]) / ABORT_WINDOW
        recent = sum(losses[-ABORT_WINDOW:]) / ABORT_WINDOW
        if recent > 2 * first:
            return f"최근 {ABORT_WINDOW}걸음 평균 오차 {recent:.4f}가 처음 {first:.4f}의 2배를 넘었다"
    return None


# ---- 파일 ----


def read_data(folder: Path) -> tuple[dict[str, list[dict]], dict[str, str]]:
    """manifest.json과 해시, 줄 수가 같은 자료만 읽는다."""
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))["files"]
    rows, hashes = {}, {}
    for name in (TRAIN_FILE, TUNE_FILE):
        body = (folder / name).read_bytes()
        hashes[name] = hashlib.sha256(body).hexdigest()
        if hashes[name] != manifest[name]["sha256"]:
            raise ValueError(f"{name}의 해시가 manifest.json과 다르다")
        # splitlines는 글 안의 U+2028에서도 줄을 나눈다
        rows[name] = [json.loads(line) for line in body.decode("utf-8").split("\n") if line]
        if len(rows[name]) != manifest[name]["n"]:
            raise ValueError(f"{name}의 문항 수가 manifest.json과 다르다")
    return rows, hashes


def make_identity(hashes: dict[str, str], model: str, smoke: bool) -> dict:
    """이어 돌아도 되는지 가르는 값: 자료, 설정, 모델."""
    return {"data": hashes, "settings": SETTINGS, "model": model, "smoke": smoke}


def write_json(path: Path, value: dict) -> None:
    """반쯤 쓴 파일이 남지 않게 옆에 쓰고 바꿔 끼운다."""
    draft = path.with_name(path.name + ".tmp")
    with draft.open("w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(draft, path)


def read_json(path: Path) -> dict | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def append_line(path: Path, value: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(value, ensure_ascii=False) + "\n")


def read_evals(path: Path) -> list[dict]:
    """꺼지면서 반쯤 쓴 줄은 건너뛴다."""
    evals = []
    for line in path.read_text(encoding="utf-8").split("\n") if path.exists() else []:
        try:
            evals.append(json.loads(line))
        except ValueError:
            continue
    return evals


def finish_checkpoint(folder: Path, marker: dict) -> None:
    """모든 파일이 디스크에 내려간 뒤에 끝까지 썼다는 표시를 마지막으로 쓴다."""
    sizes = {}
    for path in sorted(folder.iterdir()):
        with path.open("rb+") as f:
            os.fsync(f.fileno())
        sizes[path.name] = path.stat().st_size
    write_json(folder / CHECKPOINT_MARKER, {**marker, "files": sizes})
    if os.name == "posix":
        for directory in (folder, folder.parent):
            fd = os.open(directory, os.O_RDONLY)
            os.fsync(fd)
            os.close(fd)


def complete_checkpoints(out: Path) -> dict[int, Path]:
    """온전한 저장본. 표시가 없거나 깨졌거나, 적어 둔 크기와 다른 파일이 있으면 뺀다."""
    found = {}
    for folder in (out / "checkpoints").glob("step-*"):
        marker = read_json(folder / CHECKPOINT_MARKER)
        if marker is None or not marker.get("files"):
            continue
        if all((folder / name).is_file() and (folder / name).stat().st_size == size
               for name, size in marker["files"].items()):
            found[marker["step"]] = folder
    return found


def last_complete_checkpoint(out: Path) -> Path | None:
    found = complete_checkpoints(out)
    return found[max(found)] if found else None


def checkpoint_problem(marker: dict, identity: dict) -> str | None:
    different = [key for key in identity if marker["identity"].get(key) != identity[key]]
    if different:
        return f"저장본과 지금의 {', '.join(different)}이(가) 다르다. 다른 --out을 쓴다"
    return None


def preflight_problem(out: Path, identity: dict) -> str | None:
    report = read_json(out / "preflight.json")
    if report is None:
        return "사전 시험 결과가 없다. preflight를 먼저 돌린다"
    if report.get("passed") is not True:
        return "사전 시험을 통과하지 못했다"
    if report.get("identity") != identity:
        return "사전 시험을 한 자료, 설정, 모델이 지금과 다르다. preflight.json을 지우고 다시 돌린다"
    return None


def best_step(evals: list[dict], kept: set[int]) -> int | None:
    """남아 있는 저장본 중 상품 번호 오차가 가장 낮은 걸음."""
    usable = [e for e in evals if e["step"] in kept and math.isfinite(e["id_loss"])]
    return min(usable, key=lambda e: e["id_loss"])["step"] if usable else None


def resume_mismatch(expected: list[float], resumed: list[float]) -> str | None:
    """멈추지 않고 돈 값들과 이어 돈 값들이 같은지. GPU 계산은 조금씩 달라 2%까지 봐준다."""
    if len(expected) != len(resumed):
        return "걸음 수가 다르다"
    for a, b in zip(expected, resumed):
        if not abs(a - b) <= 0.005 + 0.02 * abs(a):
            return f"이어 돈 값 {b:.4f}가 그냥 돈 값 {a:.4f}와 다르다"
    return None


def is_out_of_memory(error: BaseException) -> bool:
    """GPU가 가득 차 있으면 CUDA를 켜는 것부터 실패하는데, 그때는 이름이 다른 오류가 난다."""
    return type(error).__name__ == "OutOfMemoryError" or "out of memory" in str(error).lower()


def relative_error(value, exact) -> float:
    """차이의 크기 / 기준의 크기."""
    size = float((exact**2).sum())
    difference = float(((value - exact)**2).sum())
    if size == 0:
        return 0.0 if difference == 0 else math.inf
    return math.sqrt(difference / size)


def largest_block_error(value, exact) -> float:
    """64걸음씩 끊어 본 차이 중 가장 큰 것. 한 토막만 틀리면 전체 크기에 묻힌다."""
    return max(relative_error(value[:, i:i + KERNEL_BLOCK], exact[:, i:i + KERNEL_BLOCK])
               for i in range(0, exact.shape[1], KERNEL_BLOCK))


def function_name(function) -> str:
    return f"{function.__module__}.{function.__qualname__}"


def same_function(a, b) -> bool:
    """unsloth가 모듈을 다시 읽으면 같은 코드의 함수가 새로 생긴다. 이름, 파일, 코드가 모두 같으면 같은 함수로 본다."""
    if a is b:
        return True
    codes = [getattr(f, "__code__", None) for f in (a, b)]
    return (None not in codes and codes[0] == codes[1] and codes[0].co_filename == codes[1].co_filename
            and function_name(a) == function_name(b) and not a.__closure__ and not b.__closure__)


def kernel_change(before: dict, after: dict) -> str | None:
    """검사한 함수와 모델을 불러온 뒤에 쓰이는 함수가 같은지."""
    changed = [f"{function_name(before[name])} -> {function_name(after[name])}"
               for name in before if not same_function(before[name], after[name])]
    return f"모델을 불러온 뒤 계산 함수가 바뀌었다: {', '.join(changed)}" if changed else None


def first_loss_problem(first: float, evaluation: dict) -> str | None:
    if not first <= FIRST_LOSS_LIMIT:
        return f"배우기 전 오차가 {first:.4f}다. {FIRST_LOSS_LIMIT} 이하여야 한다"
    if not all(math.isfinite(evaluation[key]) for key in ("loss", "id_loss")):
        return "오차 재기의 결과가 숫자가 아니다"
    return None


def too_long_problem(too_long: int, n_items: int) -> str | None:
    if too_long > TOO_LONG_LIMIT * n_items:
        return f"학습 문항 {n_items}개 중 {too_long}개가 {SETTINGS['max_tokens']}토큰을 넘는다. {TOO_LONG_LIMIT:.0%}까지만 된다"
    return None


def lora_problems(trainable: list[str], layer_types: list[str], family: str = FAMILY) -> list[str]:
    """학습되는 변수가 모든 언어 층의 정한 자리에만, 빠짐없이 있는지."""
    expected = set()
    attention = ("self_attn", ("q_proj", "k_proj", "v_proj", "o_proj"))
    shared = ("self_attn", ("q_proj", "k_proj", "o_proj"))   # Gemma 4의 전체를 보는 층은 k와 v를 함께 쓴다
    for i, kind in enumerate(layer_types):
        mixer = {"linear_attention": ("linear_attn", ("in_proj_qkv", "in_proj_z", "out_proj")),
                 "full_attention": shared if family == "gemma" else attention, "sliding_attention": attention}[kind]
        for part, leaves in (mixer, ("mlp", ("gate_proj", "up_proj", "down_proj"))):
            expected |= {f"language_model.layers.{i}.{part}.{leaf}.lora_{ab}" for leaf in leaves for ab in "AB"}
    found = set()
    for name in trainable:
        match = re.search(r"language_model\.layers\.\d+\..+\.lora_[AB](?=\.)", name)
        found.add(match.group() if match and "visual" not in name else name)
    return ([f"붙지 않은 곳: {name}" for name in sorted(expected - found)]
            + [f"학습되면 안 되는 곳: {name}" for name in sorted(found - expected)])


# ---- 모델 (여기부터 GPU가 있어야 돈다) ----


class CheckFailed(Exception):
    """사전 시험 하나가 떨어졌다. check를 안 적으면 아직 통과하지 못한 첫 시험이 떨어진 것이다."""

    def __init__(self, detail: str, check: str | None = None):
        super().__init__(detail)
        self.check = check


def import_unsloth(model_name: str):
    """unsloth는 transformers보다 먼저 불러야 한다. 환경 변수도 그 전에 정한다."""
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # 길이가 제각각이라 조각난다
    os.environ["UNSLOTH_COMPILE_DISABLE"] = "1"
    os.environ["UNSLOTH_DISABLE_STATISTICS"] = "1"
    if Path(model_name).is_dir():
        os.environ["HF_HUB_OFFLINE"] = "1"
    import unsloth
    return unsloth


def free_gpu_gb() -> float:
    import torch
    return torch.cuda.mem_get_info()[0] / GB


def load_items(model_name: str, rows: dict[str, list[dict]], smoke: bool) -> tuple:
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    train, train_long = build_items(tokenizer, rows[TRAIN_FILE])
    tune, tune_long = build_items(tokenizer, rows[TUNE_FILE])
    problem = too_long_problem(train_long, len(rows[TRAIN_FILE]))
    if problem:
        raise CheckFailed(problem)
    if smoke:
        train, tune = smoke_items(train, tune)
    return tokenizer, train, tune, {"train_too_long": train_long, "tune_too_long": tune_long}


def keep_inputs_on_cpu(model) -> int:
    """층마다 다시 계산하려고 들고 있는 입력을 GPU 대신 CPU 메모리에 둔다(FT_OFFLOAD=1). 값은 같고 조금 느리다.

    12B를 16비트로 올리면 24GB라, 12,000토큰짜리 문항의 48층 입력(4GB쯤)이 나눠 쓰는 GPU에 들어가지 않았다.
    """
    import torch

    class Layer(torch.autograd.Function):
        @staticmethod
        def forward(ctx, function, hidden, *rest):
            ctx.function, ctx.rest, ctx.kept = function, rest, hidden.detach().to("cpu")
            with torch.no_grad():
                output = function(hidden, *rest)
            ctx.alone = not isinstance(output, tuple)
            return output if ctx.alone else output[0]

        @staticmethod
        def backward(ctx, grad):
            hidden = ctx.kept.to(grad.device).requires_grad_()
            with torch.enable_grad():
                output = ctx.function(hidden, *ctx.rest)
            torch.autograd.backward(output if ctx.alone else output[0], grad)
            return (None, hidden.grad, *(None for _ in ctx.rest))

    def run(function, hidden, *rest):
        # 첫 층의 입력(얼려 둔 임베딩)도 기울기를 받게 해야 첫 층의 LoRA가 배운다
        return Layer.apply(function, hidden if hidden.requires_grad else hidden.detach().requires_grad_(), *rest)

    layers = [m for m in model.modules() if hasattr(m, "_gradient_checkpointing_func")]
    for layer in layers:
        layer._gradient_checkpointing_func = run
    return len(layers)


def split_wide_layers(model, size: int = MLP_CHUNK) -> int:
    """긴 문항에서 MLP를 토막으로 나눠 계산한다(FT_OFFLOAD=1). 글자마다 따로 하는 계산이라 값은 같다.

    폭이 15,360이라 12,000토큰을 한꺼번에 하면 뒤로 갈 때 3GB 넘게 잡힌다. 토막마다 다시 계산하는 만큼 조금 느리다.
    """
    import torch
    from torch.utils.checkpoint import checkpoint

    def in_parts(whole):
        def forward(x):
            if not torch.is_grad_enabled() or x.shape[1] <= size:
                return whole(x)
            return torch.cat([checkpoint(whole, part, use_reentrant=False) for part in x.split(size, dim=1)], dim=1)
        return forward

    found = [m for name, m in model.named_modules() if re.search(r"language_model\.layers\.\d+\.mlp$", name)]
    for mlp in found:
        mlp.forward = in_parts(mlp.forward)
    return len(found)


def load_model(model_name: str):
    """bf16 원본에 LoRA를 붙인다. 붙이는 일은 PEFT에 직접 시킨다.

    unsloth의 get_peft_model은 이름 목록을 자기 규칙으로 다시 걸러서, 빠지는 층이 생겨도 알기 어렵다.
    """
    import torch
    from peft import LoraConfig, get_peft_model
    from unsloth import FastLanguageModel
    base, _ = FastLanguageModel.from_pretrained(
        model_name=model_name, max_seq_length=SETTINGS["max_tokens"], dtype=torch.bfloat16,
        load_in_4bit=False, load_in_16bit=True, use_gradient_checkpointing=True,
        offload_embedding=False, use_exact_model_name=True, text_only=False, attn_implementation="sdpa")
    torch.manual_seed(SETTINGS["seed"])
    model = get_peft_model(base, LoraConfig(
        r=SETTINGS["r"], lora_alpha=SETTINGS["alpha"], lora_dropout=SETTINGS["dropout"],
        target_modules=list(SETTINGS["targets"]), bias="none", task_type="CAUSAL_LM"))
    model.get_base_model().gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if os.environ.get("FT_OFFLOAD") == "1":
        print(f"층 {keep_inputs_on_cpu(model)}개의 입력을 CPU 메모리에 두고, MLP {split_wide_layers(model)}개를 나눠 계산한다", flush=True)
    model.train()
    trainable = [name for name, p in model.named_parameters() if p.requires_grad]
    problems = lora_problems(trainable, base.config.text_config.layer_types)
    if problems:
        raise CheckFailed(f"LoRA 자리 {len(problems)}곳이 다르다. 예: {problems[0]}")
    return model


def trainable_parameters(model) -> list:
    return [p for p in model.parameters() if p.requires_grad]


def lora_size(model) -> float:
    """0에서 시작하는 lora_B의 크기. 몇 걸음으로는 오차가 거의 안 변해, 이어 돌기가 맞는지는 이 값이 잘 보여 준다."""
    return math.sqrt(sum(p.detach().float().pow(2).sum().item()
                         for name, p in model.named_parameters() if ".lora_B." in name))


def make_optimizer(model):
    from bitsandbytes.optim import AdamW8bit
    return AdamW8bit(trainable_parameters(model), lr=SETTINGS["learning_rate"],
                     weight_decay=SETTINGS["weight_decay"])


def soft_capped(scores, cap: float | None):
    """Gemma는 마지막 낱말 점수를 cap 아래로 누른다. 빼먹으면 쓸 때와 다른 점수로 배운다. Qwen에는 없다."""
    return scores if cap is None else (scores / cap).tanh() * cap


def answer_losses(model, item: dict):
    """답 토큰마다의 오차. 프롬프트 자리의 낱말 점수(수 GB)는 아예 만들지 않는다."""
    import torch
    from torch.nn.functional import cross_entropy
    from torch.utils.checkpoint import checkpoint
    base = model.get_base_model()
    ids = torch.tensor([item["input_ids"]], device="cuda")
    start, end = answer_span(item["labels"])
    # start-1 자리의 계산값이 start 자리의 토큰을 맞힌다
    body = base.model.language_model if FAMILY == "gemma" else base.model   # Gemma는 그림 자리 표시 없이는 바깥 모델이 멈춘다
    hidden = body(input_ids=ids, use_cache=False).last_hidden_state[0, start - 1:end - 1]
    target = ids[0, start:end]
    cap = getattr(base.config.text_config, "final_logit_softcapping", None)

    def chunk_losses(h, t):
        return cross_entropy(soft_capped(base.lm_head(h).float(), cap), t, reduction="none")

    return torch.cat([checkpoint(chunk_losses, hidden[i:i + LOGIT_CHUNK], target[i:i + LOGIT_CHUNK],
                                 use_reentrant=False)
                      for i in range(0, end - start, LOGIT_CHUNK)])


def accumulate(model, group: list[dict], stop) -> float | None:
    """문항 묶음의 기울기를 쌓고 답 토큰의 (무게를 준) 평균 오차를 돌려준다. 도중에 멈추라고 하면 None."""
    weights = [token_weights(item["id_mask"], SETTINGS["id_weight"]) for item in group]
    total = sum(map(sum, weights))
    loss = 0.0
    for item, weight in zip(group, weights):
        if stop():
            return None
        losses = answer_losses(model, item)
        part = (losses * losses.new_tensor(weight)).sum() / total
        part.backward()
        loss += part.item()
    return loss


def update(model, optimizer, lr: float) -> float:
    """기울기를 반영하고 그 크기를 돌려준다. 크기가 숫자가 아니면 반영하지 않는다."""
    import torch
    norm = torch.nn.utils.clip_grad_norm_(trainable_parameters(model), SETTINGS["max_grad_norm"]).item()
    if math.isfinite(norm):
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return norm


def evaluate(model, items: list[dict], stop) -> dict | None:
    """전체 오차와 상품 번호 오차. 도중에 멈추라고 하면 None."""
    import torch
    started = time.monotonic()
    loss = id_loss = 0.0
    tokens = id_tokens = 0
    model.eval()
    with torch.no_grad():
        for item in items:
            if stop():
                break
            losses = answer_losses(model, item)
            mask = torch.tensor(item["id_mask"], device=losses.device)
            loss += losses.sum().item()
            id_loss += losses[mask].sum().item()
            tokens += len(item["id_mask"])
            id_tokens += sum(item["id_mask"])
    model.train()
    if stop():
        return None
    return {"loss": loss / tokens, "id_loss": id_loss / id_tokens, "items": len(items),
            "seconds": round(time.monotonic() - started, 1)}


def save_checkpoint(model, optimizer, out: Path, step: int, total_steps: int, losses: list[float],
                    identity: dict) -> None:
    import torch
    if step in complete_checkpoints(out):
        return
    folder = out / "checkpoints" / f"step-{step:06d}"
    if folder.exists():
        shutil.rmtree(folder)   # 쓰다 만 저장본
    folder.mkdir(parents=True)
    model.save_pretrained(folder, save_embedding_layers=False)
    torch.save({"optimizer": optimizer.state_dict(), "losses": losses, "python_rng": random.getstate(),
                "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all()},
               folder / "state.pt")
    finish_checkpoint(folder, {"step": step, "total_steps": total_steps, "identity": identity})


def load_adapter(model, folder: Path) -> None:
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    result = set_peft_model_state_dict(model, load_file(folder / "adapter_model.safetensors"))
    missing = [name for name in result.missing_keys if "lora_" in name]
    if missing or result.unexpected_keys:
        raise RuntimeError(f"저장본의 LoRA가 모델과 맞지 않는다: 빠짐 {len(missing)}, 남음 {len(result.unexpected_keys)}")


def load_checkpoint(model, optimizer, folder: Path) -> list[float]:
    """LoRA, 최적화 상태, 난수를 되돌리고 그때까지의 오차를 돌려준다. 순서와 학습률은 걸음 번호로 정해진다."""
    import torch
    load_adapter(model, folder)
    state = torch.load(folder / "state.pt", map_location="cpu", weights_only=False)   # 우리가 쓴 파일이다
    optimizer.load_state_dict(state["optimizer"])
    random.setstate(state["python_rng"])
    torch.set_rng_state(state["torch_rng"])
    torch.cuda.set_rng_state_all(state["cuda_rng"])
    return state["losses"]


# ---- 사전 시험 ----


def implementation_of(function):
    """transformers가 정말로 부르는 함수. 빠른 도구를 못 찾으면 자기 느린 함수를 넣고 경고만 낸다.

    torch.compiler.disable이 씌운 껍데기도 벗긴다. unsloth가 모델을 불러올 때 씌우며, 부르는 함수는 그대로다.
    """
    while True:
        code = getattr(function, "__code__", None)
        names = getattr(code, "co_freevars", ())
        if "implementation" in names:
            name = "implementation"
        elif "fn" in names and code.co_filename.replace("\\", "/").endswith("torch/_dynamo/eval_frame.py"):
            name = "fn"
        else:
            return function
        function = function.__closure__[names.index(name)].cell_contents


def kernel_functions() -> dict:
    from transformers.models.qwen3_5 import modeling_qwen3_5 as modeling
    return {name: implementation_of(getattr(modeling, name))
            for name in ("torch_chunk_gated_delta_rule", "causal_conv1d_fn")}


def check_fast_kernels(heads: int) -> dict:
    """빠른 도구가 켜졌고, 느린 기준 함수와 값과 기울기가 같은지 본다.

    GPU와 triton 판에 따라 이 도구의 기울기가 조용히 틀린 적이 있다(flash-linear-attention #640).
    """
    import inspect

    import causal_conv1d  # noqa: F401
    import fla  # noqa: F401
    import torch
    from transformers.models.qwen3_5 import modeling_qwen3_5 as modeling
    slow = [name for name, function in kernel_functions().items() if function.__module__.startswith("transformers.")]
    if slow:
        raise CheckFailed(f"느린 함수를 쓰고 있다: {', '.join(slow)}")
    generator = torch.Generator("cuda").manual_seed(SETTINGS["seed"])

    def errors_at(length: int) -> dict:
        def noise(*shape):
            return torch.randn(1, length, heads, *shape, device="cuda", generator=generator)

        q, k, v = (noise(128).bfloat16() for _ in range(3))
        g, beta = -torch.nn.functional.softplus(noise()), noise().sigmoid().bfloat16()
        weight = noise(128)

        def run(function):
            inputs = [x.detach().requires_grad_() for x in (q, k, v, g, beta)]
            output = function(*inputs[:3], g=inputs[3], beta=inputs[4], use_qk_l2norm_in_kernel=True)[0]
            grads = torch.autograd.grad((output.float() * weight).sum(), inputs)
            return [x.detach().float() for x in (output, *grads)]

        fast = run(modeling.torch_chunk_gated_delta_rule)
        exact = run(inspect.unwrap(modeling.torch_chunk_gated_delta_rule))
        return {name: {"whole": relative_error(x, y), "largest_block": largest_block_error(x, y)}
                for name, x, y in zip(("output", "q", "k", "v", "g", "beta"), fast, exact)}

    errors = {str(length): errors_at(length) for length in KERNEL_LENGTHS}
    if not all(error <= KERNEL_LIMIT for by_name in errors.values() for pair in by_name.values()
               for error in pair.values()):
        raise CheckFailed(f"빠른 도구의 값이 기준과 다르다(한도 {KERNEL_LIMIT}): {errors}")
    return {"limit": KERNEL_LIMIT, "relative_errors": errors}


def never() -> bool:
    return False


def timed_steps(model, optimizer, items: list[dict], steps: range, total_steps: int) -> list[dict]:
    done = []
    for step in steps:
        started = time.monotonic()
        group = [items[i] for i in step_items(step, len(items))]
        loss = accumulate(model, group, never)
        norm = update(model, optimizer, learning_rate(step, total_steps))
        reason = should_abort([loss, norm])
        if reason:
            raise CheckFailed(reason)
        done.append({"loss": loss, "tokens": token_count(group), "seconds": time.monotonic() - started})
    return done


def probe(args, checks: dict, note) -> None:
    """①②④⑤⑥⑦과 ⑧의 앞 절반. 하나 끝날 때마다 note로 적어 도중에 꺼져도 어디까지 됐는지 남긴다."""
    rows, hashes = read_data(args.data)
    import_unsloth(args.model)
    import torch
    from transformers import AutoConfig

    free = free_gpu_gb()
    if free < args.min_free_gb:
        raise CheckFailed(f"빈 GPU 메모리가 {free:.1f}GB다. {args.min_free_gb}GB가 필요하다")
    note("gpu_memory", free_gb=round(free, 1))

    config = AutoConfig.from_pretrained(args.model).text_config
    linear = "linear_attention" in config.layer_types   # 이 층이 없으면 빠른 도구도 쓰지 않는다
    kernels = check_fast_kernels(config.linear_num_value_heads) if linear else {"skipped": "선형 어텐션이 없는 모델"}
    before = kernel_functions() if linear else {}
    kernels["before_load"] = {name: function_name(function) for name, function in before.items()}
    note("fast_kernels", **kernels)

    _, train, tune, excluded = load_items(args.model, rows, args.smoke)
    note("length", train=len(train), tune=len(tune), train_tokens=token_count(train),
         tune_tokens=token_count(tune), longest=max(len(i["input_ids"]) for i in train + tune), **excluded)

    model = load_model(args.model)
    after = kernel_functions() if linear else {}
    changed = kernel_change(before, after)
    if changed:
        raise CheckFailed(changed, check="fast_kernels")
    kernels["after_load"] = {name: function_name(function) for name, function in after.items()}
    note("fast_kernels", **kernels)
    note("lora_layers", layers=len(config.layer_types), parameters=sum(p.numel() for p in trainable_parameters(model)))

    longest = max(train + tune, key=lambda item: len(item["input_ids"]))
    optimizer = make_optimizer(model)
    torch.cuda.reset_peak_memory_stats()
    losses = []
    for step in range(1, 4):
        losses.append(accumulate(model, [longest], never))
        reason = should_abort([*losses, update(model, optimizer, learning_rate(step, 100))])
        if reason:
            raise CheckFailed(reason)
    evaluate(model, [longest], never)   # 첫 번째는 준비 시간이 섞인다
    torch.cuda.synchronize()
    started = time.monotonic()
    evaluation = evaluate(model, [longest], never)
    eval_seconds = time.monotonic() - started
    problem = first_loss_problem(losses[0], evaluation)
    if problem:
        raise CheckFailed(problem)
    note("longest_item", tokens=len(longest["input_ids"]), losses=losses, evaluation=evaluation,
         peak_gb=round(torch.cuda.max_memory_reserved() / GB, 1),
         eval_tokens_per_second=round(len(longest["input_ids"]) / eval_seconds, 1))

    optimizer = make_optimizer(model)
    total = PROBE_STEPS + RESUME_STEPS
    done = timed_steps(model, optimizer, train, range(1, PROBE_STEPS + 1), total)
    counted = done[1:]   # 첫 걸음에는 준비 시간이 섞인다
    note("speed", losses=[d["loss"] for d in done],
         tokens_per_second=round(sum(d["tokens"] for d in counted) / sum(d["seconds"] for d in counted), 1))

    save_checkpoint(model, optimizer, args.out / "preflight", PROBE_STEPS, total, [d["loss"] for d in done],
                    make_identity(hashes, args.model, args.smoke))
    kept_going = timed_steps(model, optimizer, train, range(PROBE_STEPS + 1, total + 1), total)
    write_json(args.out / "preflight" / "expected.json",
               {"values": [*(d["loss"] for d in kept_going), lora_size(model)]})


def probe_resume(args, checks: dict, note) -> None:
    """⑧의 뒤 절반: 새 프로세스에서 저장본을 이어 돌아 오차와 LoRA 크기가 같은지 본다."""
    rows, _ = read_data(args.data)
    import_unsloth(args.model)
    _, train, _, _ = load_items(args.model, rows, args.smoke)
    model = load_model(args.model)
    optimizer = make_optimizer(model)
    folder = last_complete_checkpoint(args.out / "preflight")
    if folder is None:
        raise CheckFailed("온전한 저장본이 없다")
    load_checkpoint(model, optimizer, folder)
    total = PROBE_STEPS + RESUME_STEPS
    done = timed_steps(model, optimizer, train, range(PROBE_STEPS + 1, total + 1), total)
    resumed = [*(d["loss"] for d in done), lora_size(model)]
    expected = read_json(args.out / "preflight" / "expected.json")["values"]
    problem = resume_mismatch(expected, resumed)
    if problem:
        raise CheckFailed(problem)
    note("resume", expected=expected, resumed=resumed)


def run_probe(args) -> int:
    """preflight가 새 프로세스로 부르는 부분. 결과를 파일로 넘긴다."""
    checks = {}
    path = args.out / "preflight" / f"{args.command}.json"

    def note(name, **numbers):
        checks[name] = {"ok": True, **numbers}
        write_json(path, checks)
        print(f"  통과: {CHECKS[name]} {numbers}", flush=True)

    try:
        {"probe": probe, "probe-resume": probe_resume}[args.command](args, checks, note)
    except CheckFailed as problem:
        write_json(path, {**checks, "failed": {"detail": str(problem), "check": problem.check}})
        return EXIT_FAILED
    except Exception as error:
        if is_out_of_memory(error):
            write_json(path, {**checks, "failed": {"detail": "GPU 메모리가 모자란다"}})
            return EXIT_FAILED
        raise
    return EXIT_OK


def preflight(args) -> int:
    started = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "preflight.json").unlink(missing_ok=True)   # 도중에 꺼지면 지난 합격이 남아 있으면 안 된다
    checks: dict[str, dict] = {}

    def finish(identity: dict | None) -> int:
        failed = False
        for name in CHECKS:
            if name not in checks:   # 앞에서 멈췄다. 처음 없는 것이 떨어진 시험이다
                detail = "앞 시험에서 멈춰 하지 못했다" if failed else "끝나지 않았다"
                checks[name] = {"ok": False, "detail": detail}
            failed = failed or not checks[name]["ok"]
        ordered = {name: checks[name] for name in CHECKS}
        write_json(args.out / "preflight.json", {"passed": not failed, "identity": identity, "checks": ordered,
                                                 "seconds": round(time.monotonic() - started)})
        for name, check in ordered.items():
            print(f"{'통과' if check['ok'] else '실패'}: {CHECKS[name]}" + ("" if check["ok"] else f" - {check['detail']}"))
        print("사전 시험을 모두 통과했다" if not failed else "사전 시험 실패. 본 학습을 시작하지 않는다")
        return EXIT_FAILED if failed else EXIT_OK

    try:
        rows, hashes = read_data(args.data)
    except (OSError, ValueError, KeyError) as problem:
        checks["data_hash"] = {"ok": False, "detail": str(problem)}
        return finish(None)
    checks["data_hash"] = {"ok": True, "train": len(rows[TRAIN_FILE]), "tune": len(rows[TUNE_FILE])}

    work = args.out / "preflight"
    if work.exists():
        shutil.rmtree(work)   # 지난 사전 시험의 찌꺼기
    work.mkdir()
    in_probe = ["gpu_memory", "fast_kernels", "length", "lora_layers", "longest_item", "speed"]
    for command, unfinished in (("probe", in_probe), ("probe-resume", ["resume"])):
        code = subprocess.run([sys.executable, str(Path(__file__).resolve()), command, "--data", str(args.data),
                               "--model", args.model, "--out", str(args.out), "--min-free-gb", str(args.min_free_gb),
                               *(["--smoke"] if args.smoke else [])]).returncode
        found = read_json(work / f"{command}.json") or {}
        problem = found.pop("failed", {"detail": f"종료 코드 {code}"})
        checks.update(found)
        if code != EXIT_OK:
            missing = [name for name in unfinished if name not in checks] or ["resume"]
            checks[problem.get("check") or missing[0]] = {"ok": False, "detail": problem["detail"]}
            return finish(make_identity(hashes, args.model, args.smoke))

    plan = plan_run(checks, args.hours - (time.monotonic() - started) / 3600)
    checks["plan"] = {"ok": plan["steps"] > 0, **plan}
    if not checks["plan"]["ok"]:
        checks["plan"]["detail"] = "남은 시간에 한 걸음도 들어가지 않는다"
    return finish(make_identity(hashes, args.model, args.smoke))


# ---- 본 학습 ----


class StopRequest:
    """끄라는 신호를 기억해 두고, 문항 하나가 끝날 때 멈춘다."""

    def __init__(self):
        self.asked = False
        for name in ("SIGTERM", "SIGINT"):
            signal.signal(getattr(signal, name), self._ask)
        # nohup으로 켰으면 접속이 끊겨도 계속 돌아야 하므로 무시하는 그대로 둔다
        if hasattr(signal, "SIGHUP") and signal.getsignal(signal.SIGHUP) != signal.SIG_IGN:
            signal.signal(signal.SIGHUP, self._ask)

    def _ask(self, *_):
        self.asked = True

    def __call__(self) -> bool:
        return self.asked


def collect_final(out: Path) -> int:
    """가져갈 LoRA 두 벌을 final/에 모으고 가장 좋은 걸음을 돌려준다. GPU가 없어도 된다."""
    kept = complete_checkpoints(out)
    last = max(kept)
    best = best_step(read_evals(out / "eval.jsonl"), set(kept)) or last
    final = out / "final"
    if final.exists():
        shutil.rmtree(final)
    for name, chosen in {"best": best, "last": last}.items():
        (final / name).mkdir(parents=True)
        for file in ADAPTER_FILES:
            shutil.copy2(kept[chosen] / file, final / name / file)
    write_json(final / "summary.json", {"best_step": best, "last_step": last, "answers_step": best})
    print(f"final/에 모았다: 상품 번호 오차가 가장 낮은 {best}걸음, 마지막 {last}걸음", flush=True)
    return best


def write_final(model, tokenizer, out: Path, step: int, tune: list[dict], stop) -> None:
    """파일을 먼저 모으고, 오래 걸리는 답 쓰기를 나중에 한다. 끄라고 하거나 시간이 다 되면 남은 답은 쓰지 않는다."""
    import torch
    best = collect_final(out)
    if best != step:
        load_adapter(model, complete_checkpoints(out)[best])
    model.eval()
    end = tokenizer.convert_tokens_to_ids(ANSWER_END)
    for item in tune[:FINAL_ANSWERS]:
        if stop():
            print("남은 답은 쓰지 않는다", flush=True)
            return
        prompt = torch.tensor([item["input_ids"][:item["prompt_tokens"]]], device="cuda")
        with torch.no_grad():
            output = model.generate(input_ids=prompt, attention_mask=torch.ones_like(prompt), do_sample=False,
                                    max_new_tokens=MAX_ANSWER_TOKENS, eos_token_id=end, pad_token_id=end)
        answer = tokenizer.decode(output[0, prompt.shape[1]:], skip_special_tokens=True)
        append_line(out / "final" / "tune_answers.jsonl", {"item_id": item["item_id"], "step": best, "answer": answer})


def collect(args) -> int:
    """메모리가 끝내 나지 않을 때 run.sh가 부른다. 있는 저장본만 모으고 답은 쓰지 않는다."""
    if not complete_checkpoints(args.out):
        print("저장본이 하나도 없다")
        return EXIT_FAILED
    collect_final(args.out)
    return EXIT_OK


def train(args) -> int:
    stop = StopRequest()
    try:
        code = run_training(args, stop)
    except Exception as error:   # 걸음을 도는 동안이 아니라 모델을 불러오거나 답을 쓰다가 난 오류
        if stop():
            traceback.print_exc()
        elif not is_out_of_memory(error):
            raise
        print("GPU 메모리가 모자라 멈춘다" if is_out_of_memory(error) else "오류가 나서 멈춘다", flush=True)
        code = EXIT_MEMORY
    # 끄라고 했으면 무엇 때문에 멈췄든 다시 켜지 않는다
    return EXIT_INTERRUPTED if stop() and code != EXIT_OK else code


def run_training(args, stop: StopRequest) -> int:
    started = time.monotonic()

    def hours_used() -> float:
        return (time.monotonic() - started) / 3600

    out = args.out
    rows, hashes = read_data(args.data)
    identity = make_identity(hashes, args.model, args.smoke)
    folder = last_complete_checkpoint(out)
    problem = preflight_problem(out, identity) or (
        checkpoint_problem(read_json(folder / CHECKPOINT_MARKER), identity) if folder else None)
    if problem:
        print(f"시작하지 않는다: {problem}")
        return EXIT_FAILED
    checks = read_json(out / "preflight.json")["checks"]

    import_unsloth(args.model)
    import torch
    if free_gpu_gb() < args.min_free_gb:
        print(f"시작하지 않는다: 빈 GPU 메모리가 {free_gpu_gb():.1f}GB다. {args.min_free_gb}GB가 필요하다")
        return EXIT_MEMORY
    tokenizer, items, tune, _ = load_items(args.model, rows, args.smoke)
    model = load_model(args.model)
    optimizer = make_optimizer(model)
    if folder:
        marker = read_json(folder / CHECKPOINT_MARKER)
        step, total_steps = marker["step"], marker["total_steps"]
        losses = load_checkpoint(model, optimizer, folder)
        print(f"{step}걸음 저장본에서 이어 돈다. 모두 {total_steps}걸음", flush=True)
    else:
        plan = plan_run(checks, args.hours - hours_used())
        step, total_steps, losses = 0, plan["steps"], []
        if total_steps < 1:
            print("시작하지 않는다: 남은 시간에 한 걸음도 들어가지 않는다")
            return EXIT_FAILED
        print(f"{plan['epochs']:.2f}바퀴 {total_steps}걸음, {plan['hours']:.1f}시간 예상", flush=True)
    per_epoch = steps_per_epoch(len(items))
    deadline = args.hours - finish_hours(checks)

    def save() -> None:
        if step:
            save_checkpoint(model, optimizer, out, step, total_steps, losses, identity)

    def measure() -> None:
        """지금 걸음의 오차를 아직 안 쟀으면 재서 적는다."""
        if step and all(e["step"] != step for e in read_evals(out / "eval.jsonl")):
            result = evaluate(model, tune, stop)
            if result:
                append_line(out / "eval.jsonl", {"step": step, **result})
                print(f"{step}걸음 저장: 오차 {result['loss']:.4f}, 상품 번호 오차 {result['id_loss']:.4f}", flush=True)

    ending, message = "done", "정한 걸음을 모두 돌았다"
    recent_hours: list[float] = []
    try:
        measure()   # 저장한 뒤 오차를 재다 꺼졌을 수 있다
        while step < total_steps and not stop():
            if hours_used() + max(recent_hours[-3:], default=0) > deadline:
                ending, message = "time", "시간이 다 되어 멈춘다"
                break
            before = hours_used()
            group = [items[i] for i in step_items(step + 1, len(items))]
            loss = accumulate(model, group, stop)
            if loss is None:
                break
            reason = should_abort([*losses, loss])
            if reason is None:
                lr = learning_rate(step + 1, total_steps)
                norm = update(model, optimizer, lr)
                reason = None if math.isfinite(norm) else "기울기가 숫자가 아니다"
            if reason:
                ending, message = "abort", reason
                break
            step += 1
            losses.append(loss)
            recent_hours.append(hours_used() - before)
            seconds, tokens = recent_hours[-1] * 3600, token_count(group)
            append_line(out / "log.jsonl", {
                "step": step, "epoch": round(step / per_epoch, 3), "loss": loss, "lr": lr, "grad_norm": norm,
                "tokens": tokens, "seconds": round(seconds, 1), "tokens_per_second": round(tokens / seconds, 1),
                "peak_gb": round(torch.cuda.max_memory_reserved() / GB, 1)})
            print(f"{step}/{total_steps} 오차 {loss:.4f} ({tokens / seconds:.0f}토큰/초)", flush=True)
            if save_due(step, per_epoch, total_steps):
                save()
                measure()
    except Exception as error:
        if not is_out_of_memory(error):
            raise
        ending, message = "memory", "GPU 메모리가 모자라 멈춘다. " + RERUN
    if stop():
        ending, message = "signal", "끄라는 신호를 받아 멈춘다. " + RERUN

    print(message, flush=True)
    optimizer.zero_grad(set_to_none=True)   # 반쯤 쌓인 묶음은 버린다. 이어 돌 때 처음부터 다시 쌓는다
    if ending != "abort":
        save()   # 이상해진 학습은 저장하지 않는다. 앞의 저장본은 남아 있다
    append_line(out / "log.jsonl", {"event": ending, "step": step, "hours": round(hours_used(), 2)})
    if ending == "memory":
        return EXIT_MEMORY
    if ending in ("done", "time"):
        measure()
    if not complete_checkpoints(out):
        print("저장본이 하나도 없다")
        return EXIT_FAILED
    if ending in ("done", "time", "abort") and not stop():
        write_final(model, tokenizer, out, step, tune, lambda: stop() or hours_used() > args.hours)
    return {"done": EXIT_OK, "time": EXIT_OK, "signal": EXIT_INTERRUPTED}.get(ending, EXIT_FAILED)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="LoRA 학습. preflight를 통과한 뒤 train을 돌린다.")
    parser.add_argument("command", choices=["preflight", "train", "collect", "probe", "probe-resume"],
                        help="collect는 run.sh가, probe와 probe-resume은 preflight가 부른다")
    parser.add_argument("--data", type=Path, required=True, help="*.sft.jsonl과 manifest.json이 있는 폴더")
    parser.add_argument("--model", required=True, help="받아 둔 원본 모델 폴더")
    parser.add_argument("--out", type=Path, required=True, help="저장본과 기록을 쓸 폴더")
    parser.add_argument("--hours", type=float, default=6.0, help="이 명령이 쓸 수 있는 시간")
    parser.add_argument("--min-free-gb", type=float, default=42.0, help="필요한 빈 GPU 메모리(GB, 10억 바이트)")
    parser.add_argument("--smoke", action="store_true", help="문항 몇 개로 끝까지 연습한다")
    args = parser.parse_args(argv)
    return {"preflight": preflight, "train": train, "collect": collect}.get(args.command, run_probe)(args)


if __name__ == "__main__":
    sys.exit(main())
