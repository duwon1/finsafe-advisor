"""상품 벡터 색인(파일 하나)과, 질문과 가까운 상품을 고르는 Retriever."""
from pathlib import Path

import numpy as np

from core.models import Product
from search.embedder import Embedder, SearchError


def product_text(product: Product) -> str:
    return f"{product.product_name} ({product.product_type})\n{product.description}"


def _normalize(vectors: np.ndarray) -> np.ndarray:
    """행마다 길이를 1로 맞춘다. 길이 0인 행은 0 그대로 둔다."""
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    safe = np.where(norms == 0, 1.0, norms)
    return (vectors / safe).astype(np.float32)


class ProductIndex:
    def __init__(self, model: str, ids: list[str], vectors: np.ndarray):
        self.model = model
        self.ids = ids
        self.vectors = vectors

    def save(self, path: Path) -> None:
        np.savez(path, model=np.array(self.model), ids=np.array(self.ids),
                 vectors=self.vectors)


def build_index(products: list[Product], embedder: Embedder) -> ProductIndex:
    raw = np.asarray(embedder.embed([product_text(p) for p in products]),
                     dtype=np.float32)
    return ProductIndex(embedder.model, [p.product_id for p in products],
                        _normalize(raw))


def load_index(path: Path) -> ProductIndex:
    path = Path(path)
    if not path.exists():
        raise SearchError(f"색인 파일이 없습니다: {path}")
    with np.load(path, allow_pickle=False) as data:
        return ProductIndex(str(data["model"]), [str(i) for i in data["ids"]],
                            data["vectors"].astype(np.float32))


class Retriever:
    def __init__(self, index: ProductIndex, embedder: Embedder):
        if index.model != embedder.model:
            raise SearchError(f"색인을 만든 임베딩 모델({index.model})과 "
                              f"지금 모델({embedder.model})이 다릅니다")
        if len(index.ids) != index.vectors.shape[0]:
            raise SearchError("색인 파일이 손상됐습니다. 색인을 다시 만드세요")
        self.index = index
        self.embedder = embedder
        self._row = {pid: i for i, pid in enumerate(index.ids)}
        self._last: tuple[str, np.ndarray] | None = None  # 마지막 질문의 벡터 하나

    def _query_vector(self, query: str) -> np.ndarray:
        last = self._last  # 한 번만 읽는다. 두 스레드가 섞여 남의 벡터를 받지 않게
        if last is not None and last[0] == query:
            return last[1]
        vector = _normalize(np.asarray(self.embedder.embed([query])[0], dtype=np.float32))
        self._last = (query, vector)
        return vector

    def check_covers(self, products: list[Product]) -> None:
        """색인에 없는 상품이 있으면 SearchError."""
        missing = sum(1 for p in products if p.product_id not in self._row)
        if missing:
            raise SearchError(f"색인에 없는 상품이 {missing}개 있습니다. 색인을 다시 만드세요")

    def plus(self, product: Product) -> "Retriever":
        """상품 하나를 더한 새 검색기. 원래 것은 그대로다."""
        vector = _normalize(np.asarray(self.embedder.embed([product_text(product)]), dtype=np.float32))
        return Retriever(ProductIndex(self.index.model, [*self.index.ids, product.product_id], np.vstack([self.index.vectors, vector])), self.embedder)

    def top_k(self, query: str, products: list[Product], k: int) -> list[Product]:
        if not products:
            return []
        self.check_covers(products)
        rows = [self._row[p.product_id] for p in products]
        scores = self.index.vectors[rows] @ self._query_vector(query)
        order = np.argsort(-scores, kind="stable")[:k]
        return [products[i] for i in order]
