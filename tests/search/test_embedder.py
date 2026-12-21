from types import SimpleNamespace

import pytest

from search.embedder import DEFAULT_EMBED_MODEL, FakeEmbedder, OllamaEmbedder, SearchError


class StubClient:
    def __init__(self, fail=False):
        self.calls, self.fail = [], fail

    def embed(self, **kwargs):
        if self.fail:
            raise ConnectionError("server down")
        self.calls.append(kwargs)
        return SimpleNamespace(embeddings=[[float(len(t))] for t in kwargs["input"]])


def test_fake_embedder_counts_vocab_words():
    e = FakeEmbedder(["채권", "주식"])
    assert e.embed(["채권 채권 주식", "예금"]) == [[2.0, 1.0], [0.0, 0.0]]
    assert e.calls == [["채권 채권 주식", "예금"]]


def test_ollama_embedder_batches_on_cpu_and_keeps_order():
    client = StubClient()
    e = OllamaEmbedder(client=client, batch_size=2)
    assert e.embed(["a", "bb", "ccc"]) == [[1.0], [2.0], [3.0]]
    assert [c["input"] for c in client.calls] == [["a", "bb"], ["ccc"]]
    assert all(c["model"] == DEFAULT_EMBED_MODEL and c["options"] == {"num_gpu": 0} for c in client.calls)


def test_model_from_env(monkeypatch):
    monkeypatch.setenv("OLLAMA_EMBED_MODEL", "other-model")
    assert OllamaEmbedder(client=StubClient()).model == "other-model"
    assert OllamaEmbedder(model="explicit", client=StubClient()).model == "explicit"


def test_server_failure_becomes_search_error():
    with pytest.raises(SearchError):
        OllamaEmbedder(client=StubClient(fail=True)).embed(["a"])


def test_empty_input_makes_no_call():
    client = StubClient()
    assert OllamaEmbedder(client=client).embed([]) == []
    assert client.calls == []


def test_wrong_vector_count_becomes_search_error():
    class Short:
        def embed(self, **kwargs):
            return SimpleNamespace(embeddings=[[1.0]])

    with pytest.raises(SearchError, match="임베딩 응답 수가 요청과 다릅니다"):
        OllamaEmbedder(client=Short()).embed(["a", "b"])


def test_malformed_response_becomes_search_error():
    class Malformed:
        def embed(self, **kwargs):
            return SimpleNamespace()

    with pytest.raises(SearchError):
        OllamaEmbedder(client=Malformed()).embed(["a"])
