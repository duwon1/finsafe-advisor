"""모델 앞의 문지기(app/gate.py). 인터넷에 열리는 것은 이것 하나다."""
import json

import httpx
import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from app import gate  # noqa: E402

KEY = "k" * 43
ASK = {"model": "gemma4:12b", "messages": [], "stream": False}


@pytest.fixture
def model():
    """모델이 받은 요청을 적어 두는 가짜 모델."""
    seen = []

    def answer(request):
        seen.append(request)
        return httpx.Response(200, json={"message": {"content": "네"}})
    return seen, httpx.AsyncClient(transport=httpx.MockTransport(answer))


def test_the_right_key_reaches_the_model(model):
    seen, http = model
    got = TestClient(gate.create_gate(KEY, "http://model:11434", http)).post("/api/chat", json=ASK, headers={"Authorization": f"Bearer {KEY}"})
    assert got.json() == {"message": {"content": "네"}}
    assert str(seen[0].url) == "http://model:11434/api/chat" and json.loads(seen[0].content) == ASK
    assert "authorization" not in seen[0].headers   # 열쇠를 모델에까지 넘기지 않는다


@pytest.mark.parametrize("header", [{}, {"Authorization": "Bearer wrong"}, {"Authorization": KEY}, {"Authorization": "Bearer "}, {"Authorization": "Bearer 열쇠".encode()}])
def test_a_wrong_key_never_reaches_the_model(model, header):
    seen, http = model
    assert TestClient(gate.create_gate(KEY, "http://model", http)).post("/api/chat", json=ASK, headers=header).status_code == 401 and not seen


@pytest.mark.parametrize("method, path", [("GET", "/"), ("GET", "/api/tags"), ("POST", "/api/pull"), ("DELETE", "/api/delete"), ("POST", "/api/embed"), ("GET", "/docs"), ("POST", "/api/chat/../pull")])
def test_even_the_right_key_opens_only_chat(model, method, path):
    """모델을 받거나 지우는 주소가 열리면 안 된다."""
    seen, http = model
    got = TestClient(gate.create_gate(KEY, "http://model", http)).request(method, path, headers={"Authorization": f"Bearer {KEY}"})
    assert got.status_code in (404, 405) and not seen


def test_a_model_that_is_off_is_an_error_not_a_crash():
    def off(_):
        raise httpx.ConnectError("꺼짐")
    http = httpx.AsyncClient(transport=httpx.MockTransport(off))
    assert TestClient(gate.create_gate(KEY, "http://model", http)).post("/api/chat", json=ASK, headers={"Authorization": f"Bearer {KEY}"}).status_code == 502


@pytest.mark.parametrize("key", [None, "", "short"])
def test_it_does_not_start_without_a_long_key(monkeypatch, key):
    monkeypatch.setattr(gate, "load_env", lambda: None)
    monkeypatch.delenv("GATE_KEY", raising=False)
    if key is not None:
        monkeypatch.setenv("GATE_KEY", key)
    with pytest.raises(SystemExit, match="GATE_KEY"):
        gate.main()


def test_our_server_speaks_to_the_gate_with_the_library_it_already_uses(model, monkeypatch):
    """ollama 라이브러리는 OLLAMA_API_KEY를 Bearer로 보낸다. 서버 코드는 그대로 두고 설정만 넣으면 된다."""
    import ollama
    monkeypatch.setenv("OLLAMA_API_KEY", KEY)
    assert ollama.Client(host="http://gate")._client.headers["authorization"] == f"Bearer {KEY}"
