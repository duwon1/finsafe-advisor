import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from finetune.merge import (
    REPORT_FILE,
    MergeError,
    add_delta,
    change_problem,
    from_bf16,
    lora_delta,
    lora_scale,
    main,
    make_zero_adapter,
    merge,
    pair_adapter,
    read_header,
    size_problem,
    split_adapter_key,
    to_bf16,
    write_safetensors,
)

LAYER_TYPES = ["linear_attention", "full_attention"]
R = 2
PREFIX = "model.language_model.layers"
# 층의 (출력, 입력) 크기. 정사각형인 것(out_proj)과 아닌 것을 섞어 뒤집힌 곱을 잡는다
SIZES = {
    f"{PREFIX}.0.linear_attn.in_proj_qkv": (8, 4), f"{PREFIX}.0.linear_attn.in_proj_z": (6, 4),
    f"{PREFIX}.0.linear_attn.out_proj": (4, 4),
    f"{PREFIX}.1.self_attn.q_proj": (8, 4), f"{PREFIX}.1.self_attn.k_proj": (6, 4),
    f"{PREFIX}.1.self_attn.v_proj": (6, 4), f"{PREFIX}.1.self_attn.o_proj": (4, 8),
    **{f"{PREFIX}.{i}.mlp.{leaf}": size for i in range(2)
       for leaf, size in (("gate_proj", (12, 4)), ("up_proj", (400, 4)), ("down_proj", (4, 12)))},
}
# 학습하지 않는 텐서. 이름 끝이 같은 mtp와 그림 부분도 그대로여야 한다
OTHERS = ["lm_head.weight", "model.language_model.embed_tokens.weight", f"{PREFIX}.0.linear_attn.in_proj_a.weight",
          f"{PREFIX}.0.mlp_norm.weight", "mtp.layers.0.mlp.gate_proj.weight", "mtp.layers.0.self_attn.q_proj.weight",
          "model.visual.blocks.0.attn.proj.weight"]
PLAIN_CONFIG = {
    "peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": "/server/Qwen3.5", "peft_version": "0.22.0",
    "inference_mode": True, "r": R, "lora_alpha": R, "lora_dropout": 0.0, "bias": "none", "init_lora_weights": True,
    "target_modules": ["q_proj"], "fan_in_fan_out": False, "use_rslora": False, "use_dora": False, "lora_bias": False,
    "modules_to_save": None, "rank_pattern": {}, "alpha_pattern": {}, "loftq_config": {}, "eva_config": None,
    "megatron_config": None, "megatron_core": "megatron.core", "use_qalora": False, "qalora_group_size": 16,
    "trainable_token_indices": None, "layer_replication": None,
}


def bf16_entry(values):
    values = np.asarray(values, dtype=np.float32)
    return "BF16", values.shape, to_bf16(values).tobytes()


def f32_entry(values):
    values = np.asarray(values, dtype=np.float32)
    return "F32", values.shape, values.tobytes()


@pytest.fixture
def base(tmp_path):
    rng = np.random.default_rng(0)
    folder = tmp_path / "base"
    folder.mkdir()
    entries = {f"{name}.weight": bf16_entry(rng.normal(size=size)) for name, size in SIZES.items()}
    entries |= {name: bf16_entry(rng.normal(size=(5, 4))) for name in OTHERS}
    signed_zero = rng.normal(size=(12, 4))
    signed_zero[0] = -0.0   # 0을 더해도 부호가 남아야 한다
    entries[f"{PREFIX}.0.mlp.gate_proj.weight"] = bf16_entry(signed_zero)
    names = sorted(entries)
    shards = {f"model.safetensors-0000{i + 1}-of-00002.safetensors": names[i::2] for i in range(2)}
    for shard, held in shards.items():
        write_safetensors(folder / shard, {name: entries[name] for name in held})
    (folder / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {name: shard for shard, held in shards.items() for name in held}}))
    (folder / "config.json").write_text(json.dumps({"text_config": {"layer_types": LAYER_TYPES}}))
    (folder / "tokenizer.json").write_text("{}")
    (folder / "chat_template.jinja").write_bytes("{{ 원본 }}\n".encode())
    (folder / ".cache").mkdir()
    return folder


def write_adapter(folder: Path, entries: dict, **config) -> Path:
    folder.mkdir(exist_ok=True)
    write_safetensors(folder / "adapter_model.safetensors", entries)
    (folder / "adapter_config.json").write_text(json.dumps({**PLAIN_CONFIG, **config}))
    return folder


def adapter_entries(scale: float = 0.05) -> dict:
    rng = np.random.default_rng(1)
    entries = {}
    for name, (rows, columns) in SIZES.items():
        entries[f"base_model.model.{name}.lora_A.weight"] = f32_entry(rng.normal(size=(R, columns)))
        entries[f"base_model.model.{name}.lora_B.weight"] = f32_entry(scale * rng.normal(size=(rows, R)))
    return entries


def tensor_bytes(folder: Path) -> dict[str, bytes]:
    found = {}
    for path in folder.glob("*.safetensors"):
        data = path.read_bytes()
        found |= {name: data[t.start:t.end] for name, t in read_header(path).items()}
    return found


def values_of(folder: Path, name: str, shape) -> np.ndarray:
    return from_bf16(np.frombuffer(tensor_bytes(folder)[name], dtype=np.uint16)).reshape(shape)


# ---- 조각 이름 ----


def test_adapter_key_points_at_the_base_tensor():
    key = "base_model.model.model.language_model.layers.3.linear_attn.in_proj_qkv.lora_B.weight"
    assert split_adapter_key(key) == ("model.language_model.layers.3.linear_attn.in_proj_qkv.weight", "B")


@pytest.mark.parametrize("key", [
    "model.language_model.layers.0.mlp.up_proj.lora_A.weight",
    "base_model.model.model.language_model.layers.0.mlp.up_proj.lora_A.default.weight",
    "base_model.model.model.language_model.layers.0.mlp.up_proj.lora_B.bias",
    "base_model.model.model.language_model.layers.0.mlp.up_proj.lora_magnitude_vector",
    "base_model.model.model.language_model.embed_tokens.lora_embedding_A",
    "base_model.model.lm_head.weight",
])
def test_unknown_adapter_key_is_refused(key):
    with pytest.raises(MergeError, match="모르는"):
        split_adapter_key(key)


def test_every_layer_is_paired():
    pairs = pair_adapter(list(adapter_entries()), LAYER_TYPES)
    assert set(pairs) == {f"{name}.weight" for name in SIZES}
    assert all(a.endswith("lora_A.weight") and b.endswith("lora_B.weight") for a, b in pairs.values())


@pytest.mark.parametrize("half", ["A", "B"])
def test_a_missing_half_is_refused(half):
    keys = [k for k in adapter_entries() if not k.endswith(f"1.self_attn.k_proj.lora_{half}.weight")]
    with pytest.raises(MergeError, match="1곳"):
        pair_adapter(keys, LAYER_TYPES)


@pytest.mark.parametrize("module", ["mtp.layers.0.mlp.up_proj", "model.visual.blocks.0.mlp.up_proj",
                                    f"{PREFIX}.2.mlp.up_proj", f"{PREFIX}.0.self_attn.q_proj"])
def test_a_layer_we_do_not_train_is_refused(module):
    extra = [f"base_model.model.{module}.lora_{half}.weight" for half in "AB"]
    with pytest.raises(MergeError, match="2곳"):
        pair_adapter([*adapter_entries(), *extra], LAYER_TYPES)


# ---- LoRA 설정 ----


def test_scale_is_alpha_over_r():
    assert lora_scale({**PLAIN_CONFIG, "r": 16, "lora_alpha": 8}) == 0.5


@pytest.mark.parametrize("change", [
    {"peft_type": "LOHA"}, {"use_dora": True}, {"use_rslora": True}, {"bias": "lora_only"}, {"lora_bias": True},
    {"modules_to_save": ["lm_head"]}, {"alpha_pattern": {"q_proj": 32}}, {"rank_pattern": {"q_proj": 8}},
    {"trainable_token_indices": [1]}, {"fan_in_fan_out": True}, {"layer_replication": [[0, 4]]},
    {"init_lora_weights": "pissa"}, {"r": 0}, {"r": None}, {"variant_from_the_future": {"on": True}},
])
def test_anything_but_plain_lora_is_refused(change):
    with pytest.raises(MergeError):
        lora_scale({**PLAIN_CONFIG, **change})


# ---- 계산 ----


def test_bf16_rounds_to_nearest_even():
    step = 2.0 ** -7
    values = np.array([1, 1 + step / 2, 1 + step * 1.5, 1 + step * 0.51, -1 - step * 0.51], dtype=np.float32)
    assert from_bf16(to_bf16(values)).tolist() == [1, 1, 1 + 2 * step, 1 + step, -1 - step]


def test_merged_layer_computes_what_base_plus_lora_computed():
    rng = np.random.default_rng(2)
    base, a, b, x = rng.normal(size=(6, 4)), rng.normal(size=(R, 4)), rng.normal(size=(6, R)), rng.normal(size=4)
    base = from_bf16(to_bf16(base.astype(np.float32)))
    merged = from_bf16(add_delta(to_bf16(base), lora_delta(a.astype(np.float32), b.astype(np.float32), 0.5)))
    rounding = 2.0 ** -8 * (np.abs(merged) @ np.abs(x))   # bf16으로 줄이며 생길 수 있는 가장 큰 차이
    assert (np.abs(merged @ x - (base @ x + 0.5 * (b @ (a @ x)))) <= rounding).all()


def test_zero_delta_keeps_every_bit():
    bits = np.array([[0x8000, 0x0000, 0x3F80, 0xBF81]], dtype=np.uint16)   # -0.0, 0.0, 1.0, -1.0...
    assert add_delta(bits, np.zeros((1, 4), np.float32)).tolist() == bits.tolist()


# 0x7FFFFFFF 같은 NaN은 bf16으로 올림하면 자리가 넘쳐 -0.0이 된다. 층 하나가 0이 되고도 멀쩡해 보인다
NOT_NUMBERS = np.array([0x7FFFFFFF, 0xFFFFFFFF, 0x7FFF8000, 0x7F800000, 0xFF800000, 0x7FC00000], np.uint32)


@pytest.mark.parametrize("bits", NOT_NUMBERS, ids=hex)
def test_broken_numbers_are_refused(bits):
    delta = np.array([[bits]], np.uint32).view(np.float32)
    with pytest.raises(MergeError, match="숫자"):
        add_delta(to_bf16(np.ones((1, 1), np.float32)), delta)


def test_a_sum_too_big_for_bf16_is_refused():
    big = np.full((1, 1), 3.3895e38, np.float32)   # float32로는 숫자지만 bf16으로 올림하면 무한대다
    with pytest.raises(MergeError, match="숫자"):
        add_delta(to_bf16(np.zeros((1, 1), np.float32)), np.nextafter(np.full((1, 1), np.inf, np.float32), 0))
    with pytest.raises(MergeError, match="숫자"):
        add_delta(to_bf16(big), big)


# ---- 바뀐 텐서 판정 ----


@pytest.mark.parametrize("changed, expect_zero, expected", [
    ({"a", "b"}, False, None),
    ({"a"}, False, "바뀌지 않았다"),
    (set(), False, "바뀌지 않았다"),
    ({"a", "b", "c"}, False, "학습하지 않은"),
    (set(), True, None),
    ({"a"}, True, "바뀌었다"),
])
def test_change_problem(changed, expect_zero, expected):
    problem = change_problem(changed, {"a", "b"}, expect_zero)
    assert problem is None if expected is None else expected in problem


@pytest.mark.parametrize("relative, share, expect_zero, expected", [
    (0.01, 0.8, False, None),
    (0.5, 0.001, False, None),
    (0.51, 0.8, False, "너무 크게"),
    (0.51, 0.8, True, "너무 크게"),
    (float("inf"), 0.8, False, "너무 크게"),
    (float("nan"), 0.8, False, "너무 크게"),
    (0.01, 0.0009, False, "거의 바뀌지"),
    (0.0, 0.0, True, None),
])
def test_size_problem(relative, share, expect_zero, expected):
    problem = size_problem("텐서", relative, share, expect_zero)
    assert problem is None if expected is None else expected in problem


# ---- 처음부터 끝까지 ----


def test_merge_changes_only_the_trained_tensors(base, tmp_path):
    entries = adapter_entries()
    adapter, out = write_adapter(tmp_path / "adapter", entries, lora_alpha=1), tmp_path / "out"
    before = tensor_bytes(base)
    merge(base, adapter, out, expect_zero=False)

    after = tensor_bytes(out)
    assert after.keys() == before.keys()
    assert {name for name in before if after[name] != before[name]} == {f"{name}.weight" for name in SIZES}
    assert tensor_bytes(base) == before
    for name, size in SIZES.items():
        a, b = (np.frombuffer(entries[f"base_model.model.{name}.lora_{half}.weight"][2], np.float32) for half in "AB")
        expected = values_of(base, f"{name}.weight", size) + 0.5 * (b.reshape(-1, R) @ a.reshape(R, -1))
        np.testing.assert_array_equal(values_of(out, f"{name}.weight", size), from_bf16(to_bf16(expected)))
    for name in ("chat_template.jinja", "tokenizer.json", "config.json", "model.safetensors.index.json"):
        assert (out / name).read_bytes() == (base / name).read_bytes()


def test_report_has_counts_hashes_and_settings(base, tmp_path):
    adapter, out = write_adapter(tmp_path / "adapter", adapter_entries()), tmp_path / "out"
    returned = merge(base, adapter, out, expect_zero=False)
    report = json.loads((out / REPORT_FILE).read_text(encoding="utf-8"))
    assert report == returned
    assert report["changed"] == report["targeted"]
    assert report["targeted"]["up_proj"] == 2 and report["targeted"]["in_proj_qkv"] == 1
    assert report["tensors"] == len(SIZES) + len(OTHERS) and report["tensors_changed"] == len(SIZES)
    assert (report["r"], report["alpha"], report["scale"], report["expect_zero"]) == (R, R, 1.0, False)
    assert len(report["base_sha256"]) == 2 and len(report["adapter_sha256"]) == 2
    assert all(len(digest) == 64 for digest in (*report["base_sha256"].values(), *report["adapter_sha256"].values()))


def test_report_says_how_much_each_kind_of_layer_changed(base, tmp_path):
    adapter, out = write_adapter(tmp_path / "adapter", adapter_entries()), tmp_path / "out"
    report = merge(base, adapter, out, expect_zero=False)
    assert report["relative_change"].keys() == report["changed_share"].keys() == report["targeted"].keys()
    for spread in (*report["relative_change"].values(), *report["changed_share"].values()):
        assert 0 < spread["min"] <= spread["median"] <= spread["max"] <= 1
    size = SIZES[f"{PREFIX}.1.self_attn.q_proj"]
    before, after = (values_of(folder, f"{PREFIX}.1.self_attn.q_proj.weight", size) for folder in (base, out))
    expected = np.linalg.norm(after - before) / np.linalg.norm(before)
    assert report["relative_change"]["q_proj"]["median"] == pytest.approx(expected, rel=0.05)
    assert report["changed_share"]["q_proj"]["median"] == (after != before).mean()


@pytest.mark.parametrize("half", ["A", "B"])
@pytest.mark.parametrize("bits", NOT_NUMBERS, ids=hex)
def test_one_broken_piece_stops_the_merge(base, tmp_path, half, bits):
    entries = adapter_entries()
    name = f"base_model.model.{PREFIX}.0.linear_attn.out_proj.lora_{half}.weight"
    entries[name] = ("F32", entries[name][1], np.full(entries[name][1], bits, np.uint32).tobytes())
    with pytest.raises(MergeError, match="숫자"):
        merge(base, write_adapter(tmp_path / "adapter", entries), tmp_path / "out", expect_zero=False)
    assert not (tmp_path / "out").exists()


def test_a_change_as_big_as_the_layer_is_refused(base, tmp_path):
    adapter = write_adapter(tmp_path / "adapter", adapter_entries(scale=5.0))
    with pytest.raises(MergeError, match="너무 크게"):
        merge(base, adapter, tmp_path / "out", expect_zero=False)
    assert not (tmp_path / "out").exists()


def test_a_layer_that_barely_changed_is_refused(base, tmp_path):
    entries = adapter_entries()
    a, b = np.zeros((R, 4)), np.zeros((400, R))
    a[0, 0] = b[0, 0] = 1.0   # 1,600개 가운데 하나만 바뀐다
    for half, values in (("A", a), ("B", b)):
        entries[f"base_model.model.{PREFIX}.1.mlp.up_proj.lora_{half}.weight"] = f32_entry(values)
    with pytest.raises(MergeError, match="거의 바뀌지"):
        merge(base, write_adapter(tmp_path / "adapter", entries), tmp_path / "out", expect_zero=False)
    assert not (tmp_path / "out").exists()


def write_hashes(base: Path, path: Path) -> list[str]:
    lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}" for p in sorted(base.glob("*.safetensors"))]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return lines


def test_the_right_base_passes_the_hash_check(base, tmp_path, capsys):
    adapter, hashes = write_adapter(tmp_path / "adapter", adapter_entries()), tmp_path / "base.sha256"
    write_hashes(base, hashes)
    assert main(["--base", str(base), "--adapter", str(adapter), "--out", str(tmp_path / "out"),
                 "--base-sha256", str(hashes)]) == 0


@pytest.mark.parametrize("damage", ["changed", "missing", "extra", "garbage", "empty"])
def test_a_different_base_is_refused(base, tmp_path, capsys, damage):
    adapter, hashes = write_adapter(tmp_path / "adapter", adapter_entries()), tmp_path / "base.sha256"
    lines = write_hashes(base, hashes)
    lines = {"changed": [lines[0], "0" * 64 + lines[1][64:]], "missing": lines[:1],
             "extra": [*lines, "0" * 64 + "  other.safetensors"], "garbage": [*lines, "이상한 줄"], "empty": []}[damage]
    hashes.write_text("\n".join(lines), encoding="utf-8")
    assert main(["--base", str(base), "--adapter", str(adapter), "--out", str(tmp_path / "out"),
                 "--base-sha256", str(hashes)]) == 1
    assert "멈춘다" in capsys.readouterr().out
    assert not (tmp_path / "out").exists()


def test_9b_hash_file_lists_the_four_shards():
    lines = (Path(__file__).parents[2] / "finetune" / "base-9b.sha256").read_text(encoding="utf-8").splitlines()
    assert [line[64:] for line in lines] == [f"  model.safetensors-0000{i}-of-00004.safetensors" for i in range(1, 5)]
    assert all(len(bytes.fromhex(line[:64])) == 32 for line in lines) and len({line[:64] for line in lines}) == 4


@pytest.mark.parametrize("name, key", [("model.safetensors.index.json", "weight_map"), ("config.json", "text_config")])
def test_a_base_without_the_needed_setting_is_refused(base, tmp_path, capsys, name, key):
    adapter = write_adapter(tmp_path / "adapter", adapter_entries())
    (base / name).write_text("{}")
    assert main(["--base", str(base), "--adapter", str(adapter), "--out", str(tmp_path / "out")]) == 1
    printed = capsys.readouterr().out
    assert "멈춘다" in printed and key in printed


def test_zero_adapter_leaves_the_model_byte_identical(base, tmp_path):
    adapter, out = tmp_path / "zero", tmp_path / "out"
    make_zero_adapter(base, adapter)
    report = merge(base, adapter, out, expect_zero=True)
    assert tensor_bytes(out) == tensor_bytes(base)
    assert report["tensors_changed"] == 0 and sum(report["targeted"].values()) == len(SIZES)


def test_an_adapter_without_effect_is_refused(base, tmp_path):
    adapter, out = tmp_path / "zero", tmp_path / "out"
    make_zero_adapter(base, adapter)
    with pytest.raises(MergeError, match="바뀌지 않았다"):
        merge(base, adapter, out, expect_zero=False)
    assert not out.exists()


def test_expect_zero_refuses_a_real_adapter(base, tmp_path):
    out = tmp_path / "out"
    with pytest.raises(MergeError, match="바뀌었다"):
        merge(base, write_adapter(tmp_path / "adapter", adapter_entries()), out, expect_zero=True)
    assert not out.exists()


def test_wrong_shape_is_refused_before_anything_is_written(base, tmp_path):
    entries = adapter_entries()
    name = f"base_model.model.{PREFIX}.0.linear_attn.out_proj.lora_B.weight"
    entries[name] = f32_entry(np.ones((R, 4)))   # 뒤집혀 저장된 조각
    with pytest.raises(MergeError, match="크기"):
        merge(base, write_adapter(tmp_path / "adapter", entries), tmp_path / "out", expect_zero=False)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("where", ["base", "adapter"])
def test_a_cut_off_file_is_refused(base, tmp_path, where):
    adapter = write_adapter(tmp_path / "adapter", adapter_entries())
    path = next(iter((base if where == "base" else adapter).glob("*.safetensors")))
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(MergeError, match="잘렸"):
        merge(base, adapter, tmp_path / "out", expect_zero=False)


def test_index_and_shards_must_agree(base, tmp_path):
    index = base / "model.safetensors.index.json"
    value = json.loads(index.read_text())
    del value["weight_map"]["lm_head.weight"]
    index.write_text(json.dumps(value))
    with pytest.raises(MergeError, match="index"):
        merge(base, write_adapter(tmp_path / "adapter", adapter_entries()), tmp_path / "out", expect_zero=False)


def test_existing_output_is_not_touched(base, tmp_path, capsys):
    adapter, out = write_adapter(tmp_path / "adapter", adapter_entries()), tmp_path / "out"
    out.mkdir()
    (out / "keep.txt").write_text("그대로", encoding="utf-8")
    assert main(["--base", str(base), "--adapter", str(adapter), "--out", str(out)]) == 1
    assert "비어 있지 않다" in capsys.readouterr().out
    assert [p.name for p in out.iterdir()] == ["keep.txt"]


def test_command_line_rehearsal(base, tmp_path, capsys):
    zero, out = str(tmp_path / "zero"), str(tmp_path / "out")
    assert main(["--make-zero-adapter", "--base", str(base), "--out", zero]) == 0
    assert main(["--base", str(base), "--adapter", zero, "--out", out, "--expect-zero"]) == 0
    assert "바뀐 텐서 0개" in capsys.readouterr().out


def test_command_line_needs_an_adapter(base, tmp_path):
    with pytest.raises(SystemExit):
        main(["--base", str(base), "--out", str(tmp_path / "out")])


# ---- Ollama 설정 ----


def test_modelfile_keeps_the_current_models_settings():
    lines = (Path(__file__).parents[2] / "finetune" / "Modelfile.template").read_text(encoding="utf-8").splitlines()
    assert [line for line in lines if line and not line.startswith("#")] == [
        "FROM __GGUF__", "TEMPLATE {{ .Prompt }}", "RENDERER qwen3.5", "PARSER qwen3.5",
        "PARAMETER top_k 20", "PARAMETER top_p 0.95", "PARAMETER presence_penalty 1.5", "PARAMETER temperature 1"]
