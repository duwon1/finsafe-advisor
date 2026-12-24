"""학습 결과(LoRA)를 원본 모델에 합친다.

    python finetune/merge.py --base 원본폴더 --adapter 학습결과폴더 --out 새폴더 --base-sha256 finetune/base-9b.sha256
    python finetune/merge.py --make-zero-adapter --base 원본폴더 --out 가짜결과폴더      # 연습용. 효과가 0이다
    python finetune/merge.py --base 원본폴더 --adapter 가짜결과폴더 --out 새폴더 --expect-zero

모델을 불러오지 않는다. 원본 safetensors를 그대로 복사하고, LoRA가 붙은 텐서의 자리에만 W + B·A·(alpha/r)를 덮어쓴다.
모델을 불러와서 다시 저장하면 transformers가 mtp.* 텐서를 버리는데 설정 파일은 있다고 적혀 있어 llama.cpp가 못 읽는
파일이 나온다. 덮어쓰기는 그런 일이 없고, 끝난 뒤 두 파일을 견주면 어느 텐서가 바뀌었는지 정확히 알 수 있다.
이 프로젝트가 쓰는 보통 LoRA만 받는다. 나머지는 조용히 틀리게 합치지 않고 멈춘다.
"""
import argparse
import hashlib
import json
import math
import re
import shutil
import struct
import sys
from collections import Counter
from pathlib import Path
from statistics import median
from typing import NamedTuple

import numpy as np

try:
    from finetune.train import ADAPTER_FILES, SETTINGS, lora_problems, write_json
except ModuleNotFoundError:   # python finetune/merge.py로 부르면 finetune 폴더에서 찾는다
    from train import ADAPTER_FILES, SETTINGS, lora_problems, write_json

CONFIG_FILE, WEIGHTS_FILE = ADAPTER_FILES
INDEX_FILE = "model.safetensors.index.json"
REPORT_FILE = "merge_report.json"
CHUNK = 64 * 2**20
MAX_RELATIVE_CHANGE = 0.5    # 학습이 층 하나를 절반 넘게 바꿀 일은 없다. 넘으면 결과가 망가진 것이다
MIN_CHANGED_SHARE = 0.001    # 학습한 층에서 바뀐 값이 이보다 적으면 효과가 없는 것과 같다

# adapter_config.json에서 값이 있어도 합치는 계산이 달라지지 않는 항목. 여기 없는 항목은 꺼져 있어야 한다.
# 이렇게 해야 PEFT에 새 변형이 생겨도 모르고 합치지 않는다.
HARMLESS = {"peft_type", "task_type", "base_model_name_or_path", "revision", "peft_version", "auto_mapping",
            "inference_mode", "r", "lora_alpha", "lora_dropout", "target_modules", "init_lora_weights", "bias",
            "megatron_core", "qalora_group_size"}


class MergeError(Exception):
    """합치면 안 되는 까닭. 사람이 읽는 문장이다."""


# ---- safetensors: 8바이트 길이 + JSON 머리말 + 빈틈없이 이어진 텐서 값 ----


class Tensor(NamedTuple):
    dtype: str
    shape: tuple[int, ...]
    start: int   # 파일 처음부터 센 자리
    end: int


def read_header(path: Path) -> dict[str, Tensor]:
    """텐서 이름과 자리. 값은 읽지 않는다. 파일에 놓인 순서대로 돌려준다."""
    size = path.stat().st_size
    with path.open("rb") as f:
        length = int.from_bytes(f.read(8), "little")
        if 8 + length > size:
            raise MergeError(f"파일이 잘렸거나 safetensors가 아니다: {path}")
        header = json.loads(f.read(length))
    header.pop("__metadata__", None)
    tensors = {name: Tensor(t["dtype"], tuple(t["shape"]), *(8 + length + offset for offset in t["data_offsets"]))
               for name, t in header.items()}
    if max((t.end for t in tensors.values()), default=0) != size:
        raise MergeError(f"파일이 잘렸거나 크기가 맞지 않는다: {path}")
    return dict(sorted(tensors.items(), key=lambda item: item[1].start))


def write_safetensors(path: Path, entries: dict[str, tuple[str, tuple[int, ...], bytes]]) -> None:
    header, offset = {}, 0
    for name, (dtype, shape, data) in entries.items():
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + len(data)]}
        offset += len(data)
    text = json.dumps(header).encode()
    text += b" " * (-len(text) % 8)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(text)) + text)
        for _, _, data in entries.values():
            f.write(data)


def read_array(path: Path, tensor: Tensor) -> np.ndarray:
    """BF16은 numpy에 없어서 uint16 비트 그대로 돌려준다."""
    dtype = {"BF16": np.uint16, "F32": np.float32}[tensor.dtype]
    with path.open("rb") as f:
        f.seek(tensor.start)
        return np.frombuffer(f.read(tensor.end - tensor.start), dtype=dtype).reshape(tensor.shape)


# ---- 계산 ----


def from_bf16(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << 16).view(np.float32)


def to_bf16(values: np.ndarray) -> np.ndarray:
    """가장 가까운 bf16 비트. 딱 가운데면 짝수 쪽이다(torch와 같다)."""
    bits = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def lora_delta(a: np.ndarray, b: np.ndarray, scale: float) -> np.ndarray:
    """더할 값 B·A·scale. float32로 계산한다."""
    with np.errstate(over="ignore", invalid="ignore"):
        return (b @ a) * np.float32(scale)


def add_delta(base_bits: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """W + delta를 float32로 계산해 한 번만 bf16으로 줄인다. PEFT의 Linear.merge와 같은 식이다.

    숫자인지는 줄이기 전에 본다. 0x7FFFFFFF 같은 NaN은 올림하면서 자리가 넘쳐 -0.0이 되어, 줄인 뒤에는 안 보인다.
    더할 값이 0인 자리는 원래 비트를 둔다. -0.0에 0.0을 더하면 0.0이 되어 안 바뀐 값이 바뀐 것으로 보인다.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        total = from_bf16(base_bits) + delta
    merged = to_bf16(total)
    if not np.isfinite(total).all() or ((merged & 0x7F80) == 0x7F80).any():
        raise MergeError("합친 값에 숫자가 아니거나 너무 큰 값이 있다. 학습 결과가 망가졌다")
    return np.where(delta == 0, base_bits, merged)


def measure_change(base_bits: np.ndarray, delta: np.ndarray, merged_bits: np.ndarray) -> tuple[float, float]:
    """‖ΔW‖/‖W‖와 실제로 바뀐 값의 비율."""
    size, change = (float(np.linalg.norm(x.astype(np.float64))) for x in (from_bf16(base_bits), delta))
    relative = change / size if size else (math.inf if change else 0.0)
    return relative, float((merged_bits != base_bits).mean())


# ---- 검사 ----


def lora_scale(config: dict) -> float:
    """보통 LoRA인지 확인하고 곱할 값 alpha/r을 돌려준다."""
    odd = {key: value for key, value in config.items() if value and key not in HARMLESS}
    if config.get("peft_type") != "LORA" or config.get("bias") != "none":
        odd |= {key: config.get(key) for key in ("peft_type", "bias")}
    if config.get("init_lora_weights") is not True:   # pissa, loftq 같은 것은 원본 값까지 바꿔 놓고 배운다
        odd["init_lora_weights"] = config.get("init_lora_weights")
    if odd:
        raise MergeError(f"보통 LoRA가 아니라 합칠 수 없다: {odd}")
    r, alpha = config.get("r"), config.get("lora_alpha")
    if not r or not alpha:
        raise MergeError(f"LoRA의 r과 alpha가 이상하다: r={r}, alpha={alpha}")
    return alpha / r


def split_adapter_key(key: str) -> tuple[str, str]:
    """학습 결과의 조각 이름을 원본 텐서 이름과 A/B로 나눈다. PEFT는 원본 모듈 이름 앞에 base_model.model.을 붙인다."""
    match = re.fullmatch(r"base_model\.model\.(.+)\.lora_([AB])\.weight", key)
    if not match:
        raise MergeError(f"학습 결과에 모르는 조각이 있다: {key}")
    return f"{match[1]}.weight", match[2]


def pair_adapter(keys: list[str], layer_types: list[str]) -> dict[str, tuple[str, str]]:
    """원본 텐서 이름 → (A 조각, B 조각). 학습할 때와 똑같은 자리에 빠짐없이 있고 남는 것이 없어야 한다."""
    halves = {split_adapter_key(key): key for key in keys}
    problems = lora_problems(keys, layer_types)
    if problems:
        raise MergeError(f"학습 결과의 자리 {len(problems)}곳이 다르다. 예: {problems[0]}")
    return {name: (halves[name, "A"], halves[name, "B"]) for name in sorted({name for name, _ in halves})}


def check_fit(name: str, base: Tensor | None, a: Tensor, b: Tensor, r: int) -> None:
    """원본 텐서가 있고, A가 (r, 입력), B가 (출력, r)인지. torch의 Linear는 (출력, 입력)으로 저장한다."""
    if base is None:
        raise MergeError(f"원본에 없는 텐서다: {name}")
    if base.dtype != "BF16" or not {a.dtype, b.dtype} <= {"F32", "BF16"}:
        raise MergeError(f"다루지 않는 숫자 형식이다: {name} 원본 {base.dtype}, A {a.dtype}, B {b.dtype}")
    if len(base.shape) != 2 or a.shape != (r, base.shape[1]) or b.shape != (base.shape[0], r):
        raise MergeError(f"크기가 맞지 않는다: {name} 원본 {base.shape}, A {a.shape}, B {b.shape}, r {r}")


def change_problem(changed: set[str], targeted: set[str], expect_zero: bool) -> str | None:
    if expect_zero:
        return f"하나도 안 바뀌어야 하는데 텐서 {len(changed)}개가 바뀌었다. 예: {min(changed)}" if changed else None
    if changed - targeted:
        return f"학습하지 않은 텐서 {len(changed - targeted)}개가 달라졌다. 예: {min(changed - targeted)}"
    if targeted - changed:
        return (f"학습한 텐서 {len(targeted)}개 중 {len(targeted - changed)}개가 바뀌지 않았다. "
                f"예: {min(targeted - changed)}")
    return None


def size_problem(name: str, relative: float, share: float, expect_zero: bool) -> str | None:
    if not relative <= MAX_RELATIVE_CHANGE:   # NaN도 걸리게 뒤집어 쓴다
        return f"너무 크게 바뀌었다: {name} ‖ΔW‖/‖W‖ = {relative:.3g} (한계 {MAX_RELATIVE_CHANGE})"
    if not expect_zero and share < MIN_CHANGED_SHARE:
        return f"거의 바뀌지 않았다: {name} 값의 {share:.4%}만 바뀌었다 (최소 {MIN_CHANGED_SHARE:.1%})"
    return None


# ---- 원본 폴더 ----


def read_setting(path: Path, *keys: str):
    value = json.loads(path.read_text(encoding="utf-8"))
    for key in keys:
        if not isinstance(value, dict) or key not in value:
            raise MergeError(f"{path}에 {'.'.join(keys)} 항목이 없다")
        value = value[key]
    return value


def read_base(base: Path) -> dict[str, dict[str, Tensor]]:
    """원본의 safetensors 파일마다 텐서 이름과 자리. index와 하나라도 다르면 멈춘다. 덜 받은 모델일 수 있다.

    파일 하나로 된 모델(Gemma 4 12B)에는 index가 없다. 나뉜 모델의 index가 빠진 것과 헷갈리지 않게 파일 이름까지 본다.
    """
    files = [path.name for path in base.glob("*.safetensors")]
    if files == ["model.safetensors"] and not (base / INDEX_FILE).exists():
        return {files[0]: read_header(base / files[0])}
    weight_map = read_setting(base / INDEX_FILE, "weight_map")
    shards = {shard: read_header(base / shard) for shard in sorted(set(weight_map.values()))}
    if {name: shard for shard, tensors in shards.items() for name in tensors} != weight_map:
        raise MergeError(f"원본의 {INDEX_FILE}과 실제 파일의 텐서가 다르다")
    return shards


def read_layer_types(base: Path) -> list[str]:
    return read_setting(base / "config.json", "text_config", "layer_types")


def read_hashes(path: Path, shards: set[str]) -> dict[str, str]:
    """sha256sum이 쓰는 "해시  파일이름" 줄. 원본의 파일 목록과 정확히 같아야 한다."""
    hashes = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64}) [ *](\S+)", line)
        if not match:
            raise MergeError(f"{path}에 읽을 수 없는 줄이 있다: {line!r}")
        hashes[match[2]] = match[1]
    if hashes.keys() != shards:
        raise MergeError(f"{path}의 파일 목록이 원본과 다르다: {sorted(hashes.keys() ^ shards)}")
    return hashes


def file_hash(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def compare_shard(base: Path, out: Path, tensors: dict[str, Tensor]) -> tuple[set[str], str]:
    """디스크에 쓴 파일을 원본과 처음부터 끝까지 견준다. 바이트가 달라진 텐서와 원본의 해시를 돌려준다."""
    if base.stat().st_size != out.stat().st_size:
        raise MergeError(f"쓴 파일의 크기가 원본과 다르다: {out}")
    changed, digest = set(), hashlib.sha256()
    with base.open("rb") as f, out.open("rb") as g:
        head = f.read(next(iter(tensors.values())).start)
        digest.update(head)
        if g.read(len(head)) != head:
            raise MergeError(f"쓴 파일의 머리말이 원본과 다르다: {out}")
        for name, tensor in tensors.items():
            left = tensor.end - tensor.start
            while left:
                block = f.read(min(left, CHUNK))
                digest.update(block)
                if g.read(len(block)) != block:
                    changed.add(name)
                left -= len(block)
    return changed, digest.hexdigest()


# ---- 명령 ----


def count_by_module(names: set[str]) -> dict[str, int]:
    return dict(sorted(Counter(name.split(".")[-2] for name in names).items()))


def refuse_existing(out: Path) -> None:
    if out.exists() and any(out.iterdir()):
        raise MergeError(f"결과 폴더가 비어 있지 않다. 지우거나 다른 이름을 준다: {out}")


def spread_by_module(values: dict[str, float]) -> dict[str, dict[str, float]]:
    groups: dict[str, list[float]] = {}
    for name, value in values.items():
        groups.setdefault(name.split(".")[-2], []).append(value)
    return {module: {"min": min(group), "median": median(group), "max": max(group)}
            for module, group in sorted(groups.items())}


def merge(base: Path, adapter: Path, out: Path, expect_zero: bool, base_sha256: Path | None = None) -> dict:
    """합치고 검사한 뒤 merge_report.json을 마지막에 쓴다. 이 파일이 있어야 온전한 결과다."""
    config = json.loads((adapter / CONFIG_FILE).read_text(encoding="utf-8"))
    scale = lora_scale(config)
    weights = adapter / WEIGHTS_FILE
    pieces = read_header(weights)
    pairs = pair_adapter(list(pieces), read_layer_types(base))
    shards = read_base(base)
    held = {name: tensor for tensors in shards.values() for name, tensor in tensors.items()}
    for name, (a, b) in pairs.items():
        check_fit(name, held.get(name), pieces[a], pieces[b], config["r"])
    expected_hashes = read_hashes(base_sha256, set(shards)) if base_sha256 else None
    refuse_existing(out)

    def values(key: str) -> np.ndarray:
        array = read_array(weights, pieces[key])
        array = from_bf16(array) if array.dtype == np.uint16 else array
        if not np.isfinite(array).all():
            raise MergeError(f"학습 결과에 숫자가 아닌 값이 있다: {key}")
        return array

    out.mkdir(parents=True, exist_ok=True)
    changed, base_hashes, relative, share = set(), {}, {}, {}
    try:
        for path in base.iterdir():
            if path.is_file() and path.suffix != ".safetensors" and path.name != REPORT_FILE:
                shutil.copyfile(path, out / path.name)
        for shard, tensors in shards.items():
            print(f"{shard}: 복사하고 합친다", flush=True)
            shutil.copyfile(base / shard, out / shard)
            with (out / shard).open("rb+") as f:
                for name in tensors.keys() & pairs.keys():
                    a, b = pairs[name]
                    before, delta = read_array(base / shard, tensors[name]), lora_delta(values(a), values(b), scale)
                    merged = add_delta(before, delta)
                    relative[name], share[name] = measure_change(before, delta, merged)
                    f.seek(tensors[name].start)
                    f.write(merged.tobytes())
            shard_changed, base_hashes[shard] = compare_shard(base / shard, out / shard, tensors)
            if expected_hashes and base_hashes[shard] != expected_hashes[shard]:
                raise MergeError(f"원본이 학습할 때 쓴 것과 다르다: {base / shard}")
            changed |= shard_changed
        for problem in (change_problem(changed, set(pairs), expect_zero),
                        *(size_problem(name, relative[name], share[name], expect_zero) for name in pairs)):
            if problem:
                raise MergeError(problem)
    except MergeError:
        shutil.rmtree(out)   # 틀린 모델을 남기면 다음 단계에서 쓸 수 있다
        raise
    report = {
        "expect_zero": expect_zero, "r": config["r"], "alpha": config["lora_alpha"], "scale": scale,
        "tensors": len(held), "tensors_changed": len(changed),
        "targeted": count_by_module(set(pairs)), "changed": count_by_module(changed),
        "relative_change": spread_by_module(relative), "changed_share": spread_by_module(share),
        "base": str(base), "base_sha256": base_hashes,
        "adapter": str(adapter), "adapter_sha256": {name: file_hash(adapter / name) for name in ADAPTER_FILES},
    }
    write_json(out / REPORT_FILE, report)
    return report


def make_zero_adapter(base: Path, out: Path) -> int:
    """학습할 때와 같은 자리에 B가 모두 0인 LoRA를 쓴다. A는 0이 아니어서 곱하고 더하는 길을 그대로 지난다."""
    refuse_existing(out)
    leaves = "|".join(SETTINGS["targets"])
    target = re.compile(rf"model\.language_model\.layers\.\d+\.\w+\.({leaves})\.weight")
    r, rng, entries = SETTINGS["r"], np.random.default_rng(SETTINGS["seed"]), {}
    for tensors in read_base(base).values():
        for name, tensor in tensors.items():
            if target.fullmatch(name):
                rows, columns = tensor.shape
                a, b = rng.normal(0, 0.01, (r, columns)).astype(np.float32), np.zeros((rows, r), np.float32)
                for half, array in (("A", a), ("B", b)):
                    key = f"base_model.model.{name.removesuffix('.weight')}.lora_{half}.weight"
                    entries[key] = ("F32", array.shape, array.tobytes())
    count = len(pair_adapter(list(entries), read_layer_types(base)))
    out.mkdir(parents=True, exist_ok=True)
    write_safetensors(out / WEIGHTS_FILE, entries)
    write_json(out / CONFIG_FILE, {
        "peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": str(base), "bias": "none",
        "r": r, "lora_alpha": SETTINGS["alpha"], "lora_dropout": SETTINGS["dropout"],
        "target_modules": SETTINGS["targets"], "init_lora_weights": True, "inference_mode": True})
    return count


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="학습 결과(LoRA)를 원본 모델에 합친다")
    parser.add_argument("--base", type=Path, required=True, help="학습할 때와 같은 원본 모델 폴더")
    parser.add_argument("--adapter", type=Path, help="adapter_config.json과 adapter_model.safetensors가 있는 폴더")
    parser.add_argument("--out", type=Path, required=True, help="새로 만들 폴더")
    parser.add_argument("--base-sha256", type=Path, metavar="FILE",
                        help='원본의 해시 목록("sha256  파일이름" 줄). 다르면 합치지 않는다')
    parser.add_argument("--expect-zero", action="store_true", help="효과 0인 연습용. 하나라도 바뀌면 실패다")
    parser.add_argument("--make-zero-adapter", action="store_true", help="연습용 LoRA를 --out에 만든다")
    args = parser.parse_args(argv)
    if args.make_zero_adapter == bool(args.adapter):
        parser.error("--adapter와 --make-zero-adapter 중 하나를 준다")
    try:
        if args.make_zero_adapter:
            print(f"효과 0인 LoRA를 {make_zero_adapter(args.base, args.out)}곳에 만들었다: {args.out}")
            return 0
        report = merge(args.base, args.adapter, args.out, args.expect_zero, args.base_sha256)
    except (MergeError, OSError, ValueError) as e:   # ValueError는 깨진 JSON
        print(f"멈춘다: {e}")
        return 1
    print(f"합쳤다: LoRA가 붙은 텐서 {sum(report['targeted'].values())}개, 바뀐 텐서 {report['tensors_changed']}개 "
          f"(전체 {report['tensors']}개)")
    for module, count in report["targeted"].items():
        print(f"  {module}: {report['changed'].get(module, 0)}/{count}, "
              f"‖ΔW‖/‖W‖ 가운데값 {report['relative_change'][module]['median']:.2%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
