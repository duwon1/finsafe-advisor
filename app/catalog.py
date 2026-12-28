"""상담이 고를 상품 목록. PRODUCT_INDEX_PATH가 있으면 AI Hub의 실제 상품을 검색하고, 없으면 가상 상품을 모두 후보로 넘긴다.

실제 상품의 이름과 설명은 저장소에 올리지 않는다. 녹화하거나 공개할 화면은 가상 상품으로 켠다.
"""
import os
from dataclasses import dataclass

from core.fixtures import load_products
from core.models import Product
from search.build import open_retriever
from search.embedder import OllamaEmbedder
from search.index import Retriever

FICTIONAL_NOTE = "여기 나오는 상품은 실제로 판매하는 상품이 아닙니다."
REAL_NOTE = "상품 정보는 AI Hub의 「금융상품·서비스 및 소비자 특성 데이터」입니다. 추천만 제공하며, 실제로 가입되지 않습니다."
EMBED_TIMEOUT = 60   # 초


@dataclass(frozen=True)
class Catalog:
    products: list[Product]
    retriever: Retriever | None
    note: str   # 메인 화면에 적는 상품의 출처


def _on_screen(product: Product) -> Product:
    """자료(fixtures)에는 진짜 상품과 헷갈리지 않게 "가상"을 붙여 둔다. 고객이 보는 이름에서는 뗀다."""
    return product.model_copy(update={"product_name": product.product_name.removeprefix("가상 "), "company": product.company.removeprefix("가상")})


def open_catalog() -> Catalog:
    if not os.environ.get("PRODUCT_INDEX_PATH"):
        return Catalog([_on_screen(p) for p in load_products()], None, FICTIONAL_NOTE)
    import ollama
    products, retriever = open_retriever(OllamaEmbedder(client=ollama.Client(timeout=EMBED_TIMEOUT)))
    return Catalog(products, retriever, REAL_NOTE)
