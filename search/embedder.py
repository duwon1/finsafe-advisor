"""임베딩 인터페이스. 테스트는 FakeEmbedder, 실제 실행은 OllamaEmbedder."""
import os
from typing import Protocol

DEFAULT_EMBED_MODEL = "bge-m3"


class SearchError(Exception):
    """검색 단계의 실패(임베딩 서버, 색인 불일치)."""


class Embedder(Protocol):
    model: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class FakeEmbedder:
    """글마다 vocab 단어가 몇 번 나오는지 센 벡터를 돌려준다."""

    model = "fake"

    def __init__(self, vocab: list[str]):
        self.vocab = list(vocab)
        self.calls: list[list[str]] = []

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [[float(text.count(word)) for word in self.vocab] for text in texts]


class OllamaEmbedder:
    def __init__(self, model: str | None = None, host: str | None = None,
                 client=None, batch_size: int = 32):
        self.model = model or os.environ.get("OLLAMA_EMBED_MODEL") or DEFAULT_EMBED_MODEL
        self.batch_size = batch_size
        if client is None:
            import ollama
            client = ollama.Client(host=host)
        self.client = client

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start:start + self.batch_size]
            try:
                # 8GB GPU에는 추천 모델이 올라가 있으므로 임베딩은 CPU로 돌린다
                response = self.client.embed(model=self.model, input=batch,
                                             options={"num_gpu": 0})
                embeddings = response.embeddings
            except Exception as e:
                raise SearchError(f"임베딩 서버 호출에 실패했습니다: {e}") from e
            if len(embeddings) != len(batch):
                raise SearchError("임베딩 응답 수가 요청과 다릅니다")
            vectors.extend(embeddings)
        return vectors
