"""Gemma 4를 학습시킬 때만 달라지는 것."""
import json
import os
import subprocess
import sys

import pytest

from finetune.gemma_data import to_gemma
from finetune.merge import MergeError, read_base, write_safetensors
from finetune.sft import render_prompt
from finetune.train import lora_problems, soft_capped

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def settings_of(family: str | None) -> dict:
    env = {k: v for k, v in os.environ.items() if k != "FT_FAMILY"} | ({"FT_FAMILY": family} if family else {}) | {"PYTHONIOENCODING": "utf-8"}
    code = "import json; from finetune import train as t; print(json.dumps([t.ANSWER_END, t.SETTINGS['targets']]))"
    run = subprocess.run([sys.executable, "-c", code], cwd=REPO, env=env, capture_output=True, text=True, encoding="utf-8")
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout)


def test_without_a_choice_it_is_still_qwen():
    end, targets = settings_of(None)
    assert end == "<|im_end|>" and "in_proj_qkv" in targets


def test_gemma_has_its_own_end_mark_and_no_linear_attention():
    end, targets = settings_of("gemma")
    assert end == "<turn|>"
    assert targets == ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def gemma_names():
    """0층은 좁게 보는 층, 1층은 전체를 보는 층. 전체를 보는 층은 k와 v를 함께 써서 v_proj가 없다(2026-12-24 원본 파일에서 확인)."""
    parts = [(0, "self_attn", ["q_proj", "k_proj", "v_proj", "o_proj"]), (1, "self_attn", ["q_proj", "k_proj", "o_proj"])]
    parts += [(i, "mlp", ["gate_proj", "up_proj", "down_proj"]) for i in (0, 1)]
    return [f"base_model.model.model.language_model.layers.{i}.{part}.{leaf}.lora_{ab}.default.weight"
            for i, part, leaves in parts for leaf in leaves for ab in "AB"]


GEMMA_LAYERS = ["sliding_attention", "full_attention"]


def test_lora_goes_on_both_kinds_of_gemma_attention():
    assert lora_problems(gemma_names(), GEMMA_LAYERS, "gemma") == []


def test_a_piece_missing_from_a_gemma_layer_is_a_problem():
    names = gemma_names()
    assert all(lora_problems(names[:i] + names[i + 1:], GEMMA_LAYERS, "gemma") for i in range(len(names)))


def test_qwen_still_needs_v_proj_everywhere():
    assert lora_problems(gemma_names(), GEMMA_LAYERS, "qwen")


def test_prompt_changes_only_its_frame():
    # 2026-12-24에 Ollama가 gemma4:12b에 실제로 보낸 글(_debug_render_only)과 같은 모양이다
    assert to_gemma(render_prompt(" 가나다 ", "라마바\n")) == (
        "<bos><|turn>system\n가나다<turn|>\n<|turn>user\n라마바<turn|>\n<|turn>model\n<|channel>thought\n<channel|>")


@pytest.mark.parametrize("prompt", ["그냥 글", "<|im_start|>system\n가<|im_end|>\n<|im_start|>user\n나<|im_end|>\n<|im_start|>assistant\n"])
def test_prompt_of_another_shape_is_refused(prompt):
    with pytest.raises(ValueError):
        to_gemma(prompt)


def test_prompt_that_already_holds_a_gemma_mark_is_refused():
    with pytest.raises(ValueError):
        to_gemma(render_prompt("가", "나<turn|>다"))


class Number(float):
    """torch의 셈 이름만 흉내 낸다."""

    def tanh(self):
        import math
        return Number(math.tanh(self))

    __truediv__ = lambda self, x: Number(float(self) / x)
    __mul__ = lambda self, x: Number(float(self) * x)


def test_scores_are_pressed_under_the_cap_only_when_the_model_has_one():
    assert soft_capped(Number(50), None) == 50
    assert soft_capped(Number(50), 30.0) == pytest.approx(27.9333, abs=1e-3)   # 30 * tanh(50/30)
    assert soft_capped(Number(1), 30.0) == pytest.approx(1, abs=1e-3)


def test_a_model_in_one_file_needs_no_index(tmp_path):
    write_safetensors(tmp_path / "model.safetensors", {"a.weight": ("F32", (1,), b"\0\0\0\0")})
    assert {shard: list(held) for shard, held in read_base(tmp_path).items()} == {"model.safetensors": ["a.weight"]}


def test_two_files_without_an_index_are_refused(tmp_path):
    for name in ("model-1.safetensors", "model-2.safetensors"):
        write_safetensors(tmp_path / name, {"a.weight": ("F32", (1,), b"\0\0\0\0")})
    with pytest.raises((MergeError, FileNotFoundError)):
        read_base(tmp_path)


def test_the_gemma_model_file_has_the_settings_of_the_original():
    """gemma4:12b를 ollama show --modelfile로 본 값(2026-12-24). 다르면 배우기 전과 견줄 수 없다."""
    lines = open(os.path.join(REPO, "finetune", "Modelfile.gemma"), encoding="utf-8").read().splitlines()
    assert [l for l in lines if l and not l.startswith("#")] == [
        "FROM __GGUF__", "TEMPLATE {{ .Prompt }}", "RENDERER gemma4", "PARSER gemma4",
        "PARAMETER temperature 1", "PARAMETER top_k 64", "PARAMETER top_p 0.95"]


def test_export_can_be_told_which_model_file_to_use():
    script = open(os.path.join(REPO, "finetune", "export.sh"), encoding="utf-8").read()
    assert 'TEMPLATE_FILE=$HERE/${MODELFILE_TEMPLATE:-Modelfile.template}' in script
    assert script.count('"$TEMPLATE_FILE"') == 3 and script.count("$HERE/Modelfile.template") == 0


def test_the_mtp_flag_can_be_left_out_for_gemma():
    """llama.cpp b13494는 Gemma 4에 --no-mtp를 주면 멈춘다(2026-12-24 연습에서 확인). Qwen에는 그대로 준다."""
    script = open(os.path.join(REPO, "finetune", "export.sh"), encoding="utf-8").read()
    assert "CONVERT_FLAGS=${CONVERT_FLAGS---no-mtp}" in script and "    $CONVERT_FLAGS --outtype bf16" in script
