"""상담이 고를 상품 목록. PRODUCT_INDEX_PATH가 있으면 AI Hub의 실제 상품을 검색하고, 없으면 가상 상품을 모두 후보로 넘긴다.

실제 상품의 이름과 설명은 저장소에 올리지 않는다. 녹화하거나 공개할 화면은 가상 상품으로 켠다.
"""
import os
from collections.abc import Callable
from dataclasses import dataclass

from core.fixtures import load_products
from core.lines import Joiner
from core.models import Product
from search.build import open_retriever
from search.embedder import OllamaEmbedder
from search.index import Retriever

FICTIONAL_NOTE = "고객과 상품은 모두 가상이고, 실제 금융상품을 권하지 않아요."
REAL_NOTE = "고객은 모두 가상이고, 상품 정보는 AI Hub의 「금융상품·서비스 및 소비자 특성 데이터」예요. 실제 가입을 권하지 않아요."
EMBED_TIMEOUT = 60   # 초


@dataclass(frozen=True)
class Catalog:
    products: list[Product]
    retriever: Retriever | None
    join: Callable[[str], str]   # 설명에서 가져온 글의 줄을 이어 고객이 읽을 문장으로 만든다
    note: str                    # 메인 화면에 적는 상품의 출처


def open_catalog() -> Catalog:
    if not os.environ.get("PRODUCT_INDEX_PATH"):
        products = load_products()
        return Catalog(products, None, Joiner(p.description for p in products).join, FICTIONAL_NOTE)
    import ollama
    products, retriever = open_retriever(OllamaEmbedder(client=ollama.Client(timeout=EMBED_TIMEOUT)))
    return Catalog(products, retriever, Joiner(p.description for p in products).join, REAL_NOTE)
