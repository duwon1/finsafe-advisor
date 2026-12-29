"""상담이 고를 상품 목록. PRODUCT_FILE이 있으면 공시에서 만든 실제 펀드를, PRODUCT_INDEX_PATH가 있으면 AI Hub의 상품을 검색한다. 둘 다 없으면 가상 상품을 모두 후보로 넘긴다.

실제 상품의 이름과 설명은 저장소에 올리지 않는다. AI Hub의 상품은 다른 사람에게 보여 줄 수 없으므로, 녹화하거나 공개할 화면은 공시의 펀드나 가상 상품으로 켠다.
"""
import os
from dataclasses import dataclass
from pathlib import Path

from core.fixtures import load_products
from core.models import Product
from search.build import open_retriever
from search.embedder import OllamaEmbedder
from search.index import Retriever, build_index

FICTIONAL_NOTE = "여기 나오는 상품은 실제로 판매하는 상품이 아닙니다."
REAL_NOTE = "상품 정보는 AI Hub의 「금융상품·서비스 및 소비자 특성 데이터」입니다."
DISCLOSED_NOTE = "상품 정보는 금융감독원 전자공시에 올라온 증권신고서에서 가져왔습니다."
EMBED_TIMEOUT = 60   # 초


@dataclass(frozen=True)
class Catalog:
    products: list[Product]
    retriever: Retriever | None
    note: str   # 푸터에 적는 상품의 출처
    listed: bool = False   # 로그인하지 않은 사람에게도 목록을 보여 줘도 되는가(수록 펀드 찾기). 적지 않으면 보여 주지 않는다


def _on_screen(product: Product) -> Product:
    """자료(fixtures)에는 진짜 상품과 헷갈리지 않게 "가상"을 붙여 둔다. 고객이 보는 이름에서는 뗀다."""
    return product.model_copy(update={"product_name": product.product_name.removeprefix("가상 "), "company": product.company.removeprefix("가상")})


def open_catalog() -> Catalog:
    disclosed = os.environ.get("PRODUCT_FILE")
    if not disclosed and not os.environ.get("PRODUCT_INDEX_PATH"):
        return Catalog([_on_screen(p) for p in load_products()], None, FICTIONAL_NOTE, listed=True)
    import ollama
    embedder = OllamaEmbedder(client=ollama.Client(timeout=EMBED_TIMEOUT))
    if disclosed:   # 몇십 개라 켤 때마다 색인을 만들어도 금방이다
        products = load_products(Path(disclosed))
        return Catalog(products, Retriever(build_index(products, embedder), embedder), DISCLOSED_NOTE, listed=True)
    products, retriever = open_retriever(embedder)
    return Catalog(products, retriever, REAL_NOTE)
