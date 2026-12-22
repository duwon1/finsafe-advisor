from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from agents.llm import FakeLLM, LLMOutputError, OllamaLLM


class Demo(BaseModel):
    name: str
    n: int


class StubClient:
    def __init__(self, contents):
        self.contents, self.calls = list(contents), []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(message=SimpleNamespace(content=self.contents.pop(0)))


def test_fake_llm_returns_in_order_and_records_calls():
    llm = FakeLLM([{"name": "a", "n": 1}, Demo(name="b", n=2)])
    assert llm.chat_json("s", "u1", Demo) == Demo(name="a", n=1)
    assert llm.chat_json("s", "u2", Demo).name == "b"
    assert [c["user"] for c in llm.calls] == ["u1", "u2"]


def test_fake_llm_invalid_output_raises():
    with pytest.raises(LLMOutputError):
        FakeLLM(["not json"]).chat_json("s", "u", Demo)


def test_ollama_llm_retries_once_then_succeeds():
    stub = StubClient(['{"name": 1}', '{"name": "a", "n": 1}'])
    assert OllamaLLM(model="m", client=stub).chat_json("s", "u", Demo) == Demo(name="a", n=1)
    assert len(stub.calls) == 2
    assert stub.calls[0]["format"] == Demo.model_json_schema()
    assert stub.calls[0]["options"]["temperature"] == 0.0
    assert stub.calls[0]["think"] is False


def test_ollama_llm_raises_after_two_bad_outputs():
    with pytest.raises(LLMOutputError):
        OllamaLLM(model="m", client=StubClient(["x", "y"])).chat_json("s", "u", Demo)


def test_ollama_llm_sets_context_and_records_tokens():
    stub = StubClient(['{"name": "a", "n": 1}'])
    llm = OllamaLLM(model="m", client=stub)
    assert llm.last_tokens is None
    llm.chat_json("s", "u", Demo)
    assert stub.calls[0]["options"]["num_ctx"] == 16384
    assert llm.last_tokens is None          # StubClient 응답에는 토큰 수가 없다


class CountingClient(StubClient):
    def __init__(self, contents, counts):
        super().__init__(contents)
        self.counts = list(counts)

    def chat(self, **kwargs):
        r = super().chat(**kwargs)
        r.prompt_eval_count, r.eval_count = self.counts.pop(0)
        return r


def test_last_tokens_adds_prompt_and_output():
    llm = OllamaLLM(model="m", client=CountingClient(['{"name": "a", "n": 1}'], [(100, 20)]))
    llm.chat_json("s", "u", Demo)
    assert llm.last_tokens == 120


def test_last_tokens_is_from_final_call_after_retry():
    client = CountingClient(['{"name": 1}', '{"name": "a", "n": 1}'], [(500, 10), (700, 30)])
    llm = OllamaLLM(model="m", client=client)
    llm.chat_json("s", "u", Demo)
    assert llm.last_tokens == 730


def test_last_tokens_none_when_one_count_missing():
    client = CountingClient(['{"name": "a", "n": 1}'], [(100, None)])
    llm = OllamaLLM(model="m", client=client)
    llm.chat_json("s", "u", Demo)
    assert llm.last_tokens is None


def test_default_model(monkeypatch):
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    assert OllamaLLM(client=StubClient([])).model == "qwen3.5:9b"
    monkeypatch.setenv("OLLAMA_MODEL", "other")
    assert OllamaLLM(client=StubClient([])).model == "other"


def test_ollama_llm_caps_the_answer_length():
    stub = StubClient(['{"name": "a", "n": 1}'])
    OllamaLLM(model="m", client=stub).chat_json("s", "u", Demo)
    assert stub.calls[0]["options"]["num_predict"] == 4096
