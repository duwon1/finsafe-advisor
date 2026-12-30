"""Modal에 올리는 프로그램(deploy/modal_ollama.py). modal은 이 저장소가 쓰는 도구가 아니라서, 적어 두기만 하는 가짜 modal을 끼워 진짜 파일을 돌려 본다."""
import http.client
import importlib.util
import re
import sys
import types
import urllib.error
from pathlib import Path

import pytest

from agents.llm import DEFAULT_MODEL, NUM_CTX
from search.embedder import DEFAULT_EMBED_MODEL

ROOT = Path(__file__).parents[2]


class Fake(types.ModuleType):
    """부른 것을 이름과 함께 적어 둔다. 꾸미는 함수는 받은 것을 그대로 돌려준다."""

    def __init__(self):
        super().__init__("modal")
        self.calls, self.image_env = [], {}
        self.App = lambda name: types.SimpleNamespace(**{kind: self.mark(kind, name) for kind in ("cls", "function", "server", "local_entrypoint")})
        self.enter, self.concurrent, self.web_server = self.mark("enter"), self.mark("concurrent"), self.mark("web_server")
        self.Volume = types.SimpleNamespace(from_name=lambda name, **k: self.calls.append(("volume", (name,), k, None)) or types.SimpleNamespace(commit=lambda: None))
        image = types.SimpleNamespace(entrypoint=lambda _: image, env=lambda values: self.image_env.update(values) or image)
        self.Image = types.SimpleNamespace(from_registry=lambda *a, **k: image)

    def mark(self, kind, app=None):
        def take(*args, **named):
            if app:
                named["app"] = app
            def decorate(made):
                self.calls.append((kind, args, named, made.__name__))
                return made
            return decorate
        return take

    def of(self, kind):
        return [(args, named, name) for k, args, named, name in self.calls if k == kind]


@pytest.fixture
def ours(monkeypatch):
    fake = Fake()
    monkeypatch.setitem(sys.modules, "modal", fake)
    spec = importlib.util.spec_from_file_location("modal_ollama", ROOT / "deploy" / "modal_ollama.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, fake


@pytest.fixture
def box(ours, monkeypatch, tmp_path):
    """켜지는 일을 흉내 낸다. asked에 Ollama에 부탁한 것이 쌓인다."""
    module, _ = ours
    asked, broken = [], set()

    def ask(path, body=None, timeout=30):
        asked.append((path, body))
        if body and body["model"] in broken:
            raise urllib.error.HTTPError(path, 404, "없는 모델", None, None)
        return {"models": [{"name": m, "size": 8e9, "size_vram": 8e9} for m in module.MODELS if m not in broken]}
    def serve():
        asked.append(("서버", sorted(f.name for f in module.MADE.iterdir()) if module.MADE.exists() else []))
        return "켜짐"
    monkeypatch.setattr(module, "MADE", tmp_path / "made")
    monkeypatch.setattr(module, "KEPT", tmp_path / "kept")
    monkeypatch.setattr(module, "_card", lambda: "A10-590.1")
    monkeypatch.setattr(module, "_serve", serve)
    monkeypatch.setattr(module, "_ask", ask)
    return module.Ollama(), asked, broken


# ---- 돈 ----

def test_only_one_cheap_gpu_and_only_while_someone_talks(ours):
    module, fake = ours
    ((_, server, _),) = fake.of("cls")
    assert server["max_containers"] == 1
    assert 30 <= server["scaledown_window"] == module.IDLE <= 600
    everything = [named for _, _, named, _ in fake.calls]
    assert not any(k in named for named in everything for k in ("min_containers", "buffer_containers"))   # 쉬어도 켜 두는 것
    assert [name for _, named, name in fake.of("function") if "gpu" in named] == []   # 받아 두고 확인하는 일에는 GPU를 쓰지 않는다
    assert not any(k in named for named in everything for k in ("region", "nonpreemptible"))   # 값이 1.15~3배가 된다


def test_the_next_card_is_taken_when_the_cheapest_is_sold_out(ours):
    """2026-12-30에 L4가 동나서 200초를 기다려도 켜지지 않았고, 같은 때 A10은 4초 만에 나왔다. 한 종류만 적으면 고객이 그만큼 기다린다."""
    _, fake = ours
    ((_, server, _),) = fake.of("cls")
    assert server["gpu"] == ["L4", "A10"]   # 앞의 것부터 찾는다. 둘 다 24GB라 두 모델이 함께 올라간다


def test_handling_the_files_never_touches_the_gpu(ours):
    """한 앱에 두면 파일만 옮길 때도 GPU 프로그램이 함께 뜬다."""
    _, fake = ours
    ((_, server, _),) = fake.of("cls")
    prep = {name: named["app"] for kind in ("function", "local_entrypoint") for _, named, name in fake.of(kind)}
    assert set(prep) == {"fetch", "check", "put"} and server["app"] not in prep.values()


def test_a_missing_model_does_not_kill_the_server(box):
    """켜지다 죽으면 Modal이 끝없이 다시 켜서 돈이 든다. 문을 열고 기록만 남기면 상담은 안내 글로 끝나고 곧 잠든다."""
    server, asked, broken = box
    broken.add("ft-gemma1-12b")
    server.wake()
    assert [body["model"] for path, body in asked if path == "/api/generate"].count("ft-gemma1-12b") == 1


@pytest.mark.parametrize("where, error", [
    ("/api/generate", http.client.IncompleteRead(b"")), ("/api/chat", ValueError("JSON이 아닌 답")),   # 답하다 끊기거나 이상한 답
    ("/api/ps", ConnectionRefusedError("올린 뒤에 Ollama가 죽음")), ("/api/ps", TimeoutError()), ("/api/ps", KeyError("models"))])
def test_nothing_that_goes_wrong_while_waking_kills_it(box, ours, monkeypatch, where, error):
    """죽으면 Modal이 끝없이 다시 켠다. 문을 열어 두면 상담은 안내 글로 끝나고 1분 뒤에 잠든다."""
    server, _, _ = box
    module, _ = ours
    fine = module._ask

    def ask(path, body=None, timeout=30):
        if path == where:
            raise error
        return fine(path, body, timeout)
    monkeypatch.setattr(module, "_ask", ask)
    server.wake()


def test_a_card_without_a_name_does_not_kill_it(ours, monkeypatch):
    module, _ = ours

    def gone(*_, **__):
        raise FileNotFoundError("nvidia-smi")
    monkeypatch.setattr(module.subprocess, "run", gone)
    assert module._card()


def test_waking_gives_up_before_modal_does(box, ours, monkeypatch):
    """Modal이 정한 시간을 넘기면 켜지다 죽은 것으로 센다."""
    server, _, _ = box
    module, fake = ours
    waits, fine = [], module._ask
    monkeypatch.setattr(module, "_ask", lambda path, body=None, timeout=30: waits.append((path, body and body["model"], timeout)) or fine(path, body, timeout))
    server.wake()
    ((_, named, _),) = fake.of("cls")
    one = [sum(t for _, m, t in waits if m == model) for model in module.MODELS]
    assert max(one) + 60 + 30 < named["startup_timeout"]   # Ollama가 켜지기를 기다리는 60초와 확인하는 30초를 더해도


# ---- 열쇠 ----

def test_no_one_gets_in_without_the_key(ours):
    """Ollama에는 열쇠를 보는 기능이 없고 모델을 지우는 주소까지 열린다."""
    module, fake = ours
    ((args, named, _),) = fake.of("web_server")
    assert args == (module.PORT,) and named["requires_proxy_auth"] is True
    assert not fake.of("server") and "forward" not in (ROOT / "deploy" / "modal_ollama.py").read_text(encoding="utf-8")


# ---- 작동 ----

def test_both_models_are_ready_before_the_door_opens(box, ours):
    """길이가 다르면 Ollama가 첫 답에서 모델을 다시 불러와, 미리 깨운 보람이 없다."""
    server, asked, _ = box
    module, fake = ours
    assert [name for _, _, name in fake.of("enter")] == ["wake"]
    server.wake()
    loaded = {body["model"]: body["options"]["num_ctx"] for path, body in asked if path == "/api/generate"}
    assert loaded == {DEFAULT_MODEL: NUM_CTX, "ft-gemma1-12b": NUM_CTX}


def test_what_the_card_compiled_is_kept_for_the_next_time(box, ours):
    """그래픽카드용 계산 프로그램을 켤 때마다 새로 만드느라 150초가 걸렸다(2026-12-30 A10). 만든 것을 두었다가 꺼내 쓴다."""
    server, asked, _ = box
    module, fake = ours
    assert fake.image_env["CUDA_CACHE_PATH"] == "/made" and int(fake.image_env["CUDA_CACHE_MAXSIZE"]) >= 2**30
    module.MADE.mkdir()
    (module.MADE / "kernel").write_text("만든 것")
    server.wake()
    assert (module.KEPT / "A10-590.1.tar").exists()
    (module.MADE / "kernel").unlink()   # 새 컨테이너에는 없다
    asked.clear()
    server.wake()
    assert asked[0] == ("서버", ["kernel"])   # Ollama를 켜기 전에 꺼내 둔다


def test_another_card_makes_its_own(box, ours, monkeypatch):
    """L4에서 만든 것은 A10에서 못 쓰고, 드라이버가 바뀌어도 못 쓴다."""
    server, asked, _ = box
    module, _ = ours
    module.MADE.mkdir()
    (module.MADE / "kernel").write_text("A10에서 만든 것")
    server.wake()
    (module.MADE / "kernel").unlink()
    asked.clear()
    monkeypatch.setattr(module, "_card", lambda: "L4-590.1")
    server.wake()
    assert asked[0] == ("서버", []) and (module.KEPT / "L4-590.1.tar").exists()


def test_a_broken_copy_does_not_stop_it_from_waking(box, ours):
    """꺼내지 못하면 느릴 뿐이다. 켜지다 죽으면 끝없이 다시 켜진다. 못 쓰는 것은 새것으로 바꾼다."""
    server, asked, _ = box
    module, _ = ours
    module.KEPT.mkdir()
    (module.KEPT / "A10-590.1.tar").write_text("깨진 파일")
    server.wake()
    assert {body["model"] for path, body in asked if path == "/api/generate"} == set(module.MODELS)
    assert (module.KEPT / "A10-590.1.tar").read_bytes() != "깨진 파일".encode()


def test_it_answers_one_question_before_the_door_opens(box):
    """올리기만 하면 첫 질문에서 남은 계산 프로그램을 마저 만드느라 고객이 70초를 기다린다."""
    server, asked, _ = box
    server.wake()
    practice = [body for path, body in asked if path == "/api/chat"]
    assert {body["model"] for body in practice} == {DEFAULT_MODEL, "ft-gemma1-12b"}
    assert all(body["options"]["num_ctx"] == NUM_CTX and body["think"] is False and body["format"] and len(body["messages"][0]["content"]) > 1000 for body in practice)   # 상담과 같은 모양이어야 같은 것을 만든다


def test_ollama_reads_the_shelf_and_answers_from_outside(ours):
    module, fake = ours
    shelf = fake.image_env["OLLAMA_MODELS"]
    assert fake.image_env["OLLAMA_HOST"] == f"0.0.0.0:{module.PORT}" and fake.image_env["OLLAMA_KEEP_ALIVE"] == "-1"
    assert all(shelf in named["volumes"] for _, named, _ in fake.of("cls") + fake.of("function"))
    ((_, named, _),) = [(a, n, x) for k, a, n, x in fake.calls if k == "volume"]
    assert named["version"] == 2   # 큰 모델 파일은 새 방식(v2)이 맞고, 만든 뒤에는 바꿀 수 없다


def test_the_model_that_finds_similar_funds_is_there_too(ours):
    """실제 펀드를 넣으면 질문을 벡터로 바꿔 비슷한 펀드를 찾는다. 이 모델이 없으면 추천이 멈춘다."""
    module, fake = ours
    assert module.EMBEDDER == DEFAULT_EMBED_MODEL and int(fake.image_env["OLLAMA_MAX_LOADED_MODELS"]) == len(module.MODELS) + 1


def test_the_trained_model_goes_where_ollama_looks(ours, tmp_path, monkeypatch):
    module, _ = ours
    for name in ("manifest.json", "sha256-aa", "sha256-bb"):
        (tmp_path / name).write_text("x")
    put = {}

    class Up:
        def __enter__(self): return self
        def __exit__(self, *_): pass
        def put_file(self, here, there): put[there] = Path(here).name
    monkeypatch.setattr(module, "shelf", types.SimpleNamespace(batch_upload=lambda force: Up()))
    module.put(str(tmp_path))
    assert put == {"/blobs/sha256-aa": "sha256-aa", "/blobs/sha256-bb": "sha256-bb", "/manifests/registry.ollama.ai/library/ft-gemma1-12b/latest": "manifest.json"}


def test_the_screen_wakes_it_again_before_it_falls_asleep(ours):
    """화면이 켜져 있다고 믿는 시간이 더 길면, 잠든 AI를 깨우지 않는다."""
    screen = (ROOT / "web" / "src" / "chat" / "awake.js").read_text(encoding="utf-8")
    assert int(re.search(r"const NAP = (\d+)_000;", screen)[1]) < ours[0].IDLE
