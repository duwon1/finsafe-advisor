"""우리 모델을 Modal에서 돌린다. 요청이 올 때만 켜지고, 1분 동안 아무도 말하지 않으면 꺼진다.

  modal run deploy/modal_ollama.py::prep.fetch                  학습하지 않은 모델들을 받아 둔다
  modal run deploy/modal_ollama.py::prep.put --folder <모델 폴더> 학습한 Gemma를 올린다
  modal run deploy/modal_ollama.py::prep.check                  세 모델이 다 있는지 GPU 없이 확인한다. 주소를 열기 전에 꼭 한다
  modal deploy deploy/modal_ollama.py                           주소를 연다

사이트는 OLLAMA_HOST에 그 주소를, OLLAMA_API_KEY에 Modal의 열쇠(wk-….ws-…)를 넣는다. 까닭과 정한 값은 docs/specs/2026-12-29-modal-design.md에 있다.
"""
import json
import os
import subprocess
import tarfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

VERSION = "0.40.26"   # Ollama
MODELS = ("gemma4:12b", "ft-gemma1-12b")   # 말을 읽고 답하는 모델, 상품을 고르는 모델
EMBEDDER = "bge-m3"   # 질문과 비슷한 펀드를 찾는 모델(1.2GB). 실제 펀드를 넣으면 쓴다. 쓸 때 올라오므로 미리 올리지 않는다
NUM_CTX = 16384   # agents/llm.py와 같아야 한다. 다르면 첫 답에서 모델을 다시 불러온다
GPU = ["L4", "A10"]   # 앞의 것부터 찾는다. L4가 두 모델이 함께 올라가는 것 가운데 가장 싸지만 동날 때가 있다
IDLE = 60   # 초. 마지막 답 뒤에 켜 두는 시간. 길수록 무료 시간이 빨리 준다
PORT = 11434
MADE = Path("/made")   # 그래픽카드용 계산 프로그램. Ollama가 처음 계산할 때 CPU로 만들어 여기에 둔다. 처음부터 만들면 150초가 걸린다
KEPT = Path("/models/made")   # 만든 것을 다음에 켤 때 꺼내 쓰려고 두는 곳. 카드와 드라이버마다 따로다
PRACTICE = "고객이 한 말을 읽고 원하는 상품의 종류와 기간을 정리해 주세요. " * 60   # 문을 열기 전에 해 보는 질문. 상담만큼 길어야 상담에 쓸 것이 다 만들어진다
HERE = f"http://127.0.0.1:{PORT}"

app = modal.App("finsafe-ai")
prep = modal.App("finsafe-ai-prep")   # 모델을 받고 올리고 확인하는 일. GPU를 쓰지 않아 따로 둔다
shelf = modal.Volume.from_name("finsafe-models", create_if_missing=True, version=2)
image = modal.Image.from_registry(f"ollama/ollama:{VERSION}", add_python="3.12").entrypoint([]).env({
    "OLLAMA_HOST": f"0.0.0.0:{PORT}", "OLLAMA_MODELS": "/models", "OLLAMA_KEEP_ALIVE": "-1",   # 꺼지는 것은 Modal이 정한다
    "OLLAMA_MAX_LOADED_MODELS": str(len(MODELS) + 1), "OLLAMA_NUM_PARALLEL": "2",
    "CUDA_CACHE_PATH": "/made", "CUDA_CACHE_MAXSIZE": str(4 * 2**30)})


def _ask(path: str, body: dict | None = None, timeout: int = 30) -> dict:
    data = None if body is None else json.dumps(body).encode()
    with urllib.request.urlopen(urllib.request.Request(HERE + path, data, {"Content-Type": "application/json"}), timeout=timeout) as got:
        return json.load(got)


def _load(model: str) -> None:
    """그래픽카드에 올리고 한 번 답하게 해 본다. 실패해도 멈추지 않는다. 켜지다 죽으면 Modal이 끝없이 다시 켜서 돈이 든다."""
    shape = {"type": "object", "properties": {"kind": {"type": "string"}, "months": {"type": "integer"}}, "required": ["kind", "months"]}
    try:
        _ask("/api/generate", {"model": model, "stream": False, "options": {"num_ctx": NUM_CTX}}, timeout=200)
        _ask("/api/chat", {"model": model, "messages": [{"role": "user", "content": PRACTICE}], "format": shape, "think": False, "stream": False,
                           "options": {"num_ctx": NUM_CTX, "num_predict": 40, "temperature": 0}}, timeout=200)
    except Exception as error:   # 답하다 끊기거나 이상한 답이 와도 마찬가지다
        print(f"못 올림: {model}: {error!r}")


def _card() -> str:
    """만든 계산 프로그램은 카드의 종류와 드라이버가 같아야 쓸 수 있다."""
    try:
        said = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    except OSError:
        said = ""
    return said.replace(", ", "-").replace(" ", "_") or "unknown"


def _on_card() -> str:
    """기록에만 쓴다. 앞뒤 숫자가 다르면 일부가 CPU로 돌아 느리다."""
    try:
        return ", ".join(f"{m['name']} {m['size_vram'] / 1e9:.1f}/{m['size'] / 1e9:.1f}GB" for m in _ask("/api/ps")["models"])
    except Exception as error:
        return f"모름({error!r})"


def _made() -> set[tuple[str, int]]:
    return {(str(f.relative_to(MADE)), f.stat().st_size) for f in MADE.rglob("*") if f.is_file()}


def _take_out(kept: Path) -> bool:
    try:
        with tarfile.open(kept) as tar:
            tar.extractall(MADE, filter="data")
        return True
    except (OSError, tarfile.TarError):   # 처음 만난 카드이거나 깨진 파일이다. 이번에 만들어 다시 둔다
        return False


def _put_away(kept: Path) -> None:
    try:
        kept.parent.mkdir(exist_ok=True)
        half = kept.with_suffix(".half")
        with tarfile.open(half, "w") as tar:
            tar.add(MADE, arcname=".")
        os.replace(half, kept)
        shelf.commit()
    except Exception as error:   # 못 두면 다음에 느릴 뿐이다. 여기서 죽으면 끝없이 다시 켜진다
        print(f"계산 프로그램을 못 둠: {error}")


def _serve() -> subprocess.Popen:
    server = subprocess.Popen(["ollama", "serve"])
    for _ in range(300):
        try:
            _ask("/api/version")
            return server
        except OSError:
            time.sleep(0.2)
    raise RuntimeError("Ollama가 켜지지 않았다")


@app.cls(image=image, gpu=GPU, cpu=2, memory=4096, volumes={"/models": shelf}, max_containers=1, scaledown_window=IDLE,
         timeout=300, startup_timeout=600)
@modal.concurrent(max_inputs=8)
class Ollama:
    @modal.enter()
    def wake(self) -> None:
        """두 모델을 모두 올린 다음에 손님을 받는다. 그래서 먼저 온 요청은 여기서 기다린다."""
        began, kept = time.time(), KEPT / f"{_card()}.tar"
        MADE.mkdir(exist_ok=True)
        taken = _take_out(kept)
        before = _made()
        self.server = _serve()
        with ThreadPoolExecutor() as both:
            list(both.map(_load, MODELS))
        print(f"켜짐 {time.time() - began:.1f}초, {kept.stem} 계산 프로그램 {'꺼내 씀' if taken else '새로 만듦'}, 그래픽카드에 올라간 양 {_on_card()}")
        if not taken or _made() != before:
            _put_away(kept)

    @modal.web_server(PORT, startup_timeout=60, requires_proxy_auth=True)
    def api(self) -> None:
        """Ollama의 주소를 그대로 연다. 열쇠가 없는 요청은 Modal이 돌려보낸다."""


@prep.function(image=image, volumes={"/models": shelf}, timeout=1800)
def fetch() -> None:
    """학습하지 않은 Gemma와 비슷한 펀드를 찾는 모델을 Ollama에서 받아 둔다."""
    _serve()
    for name in (MODELS[0], EMBEDDER):
        subprocess.run(["ollama", "pull", name], check=True)
    shelf.commit()
    print({m["name"]: m["digest"][:12] for m in _ask("/api/tags")["models"]})


@prep.function(image=image, volumes={"/models": shelf}, timeout=120)
def check() -> None:
    _serve()
    have = {m["name"].removesuffix(":latest"): f"{m['size'] / 1e9:.1f}GB {m['digest'][:12]}" for m in _ask("/api/tags")["models"]}
    print(have)
    if missing := {*MODELS, EMBEDDER} - set(have):
        raise SystemExit(f"없는 모델: {missing}")


@prep.local_entrypoint()
def put(folder: str) -> None:
    """이 컴퓨터에 있는 학습한 모델(manifest.json과 sha256-… 파일들)을 Ollama가 쓰는 자리에 올린다."""
    files = Path(folder)
    with shelf.batch_upload(force=True) as up:
        for blob in files.glob("sha256-*"):
            up.put_file(blob, f"/blobs/{blob.name}")
        up.put_file(files / "manifest.json", f"/manifests/registry.ollama.ai/library/{MODELS[1]}/latest")
    print("올림", [f.name[:19] for f in files.iterdir()])
