from pathlib import Path

import numpy as np
import pytest

from core.models import Product
from search.embedder import FakeEmbedder, SearchError
from search.index import Retriever, build_index, load_index, product_text


def product(pid, name, description, ptype="채권형"):
    return Product(product_id=pid, category="증권", product_type=ptype, product_name=name,
                   company="", risk_grade=5, description=description)


BOND = product("P1", "가짜 채권 펀드", "채권 채권 채권에 투자한다")
MIXED = product("P2", "가짜 혼합 펀드", "채권 주식에 투자한다", "혼합형")
STOCK = product("P3", "가짜 주식 펀드", "주식 주식 주식에 투자한다", "주식형")
ALL = [BOND, MIXED, STOCK]


def retriever(products=ALL):
    e = FakeEmbedder(["채권", "주식"])
    return Retriever(build_index(products, e), e), e


def test_product_text_has_name_type_and_description():
    assert product_text(BOND) == "가짜 채권 펀드 (채권형)\n채권 채권 채권에 투자한다"


def test_ranks_by_similarity():
    r, _ = retriever()
    assert [p.product_id for p in r.top_k("주식 펀드 추천", ALL, 2)] == ["P3", "P2"]
    assert [p.product_id for p in r.top_k("채권", ALL, 3)] == ["P1", "P2", "P3"]


def test_only_ranks_the_products_given():
    r, _ = retriever()
    assert [p.product_id for p in r.top_k("주식", [BOND, MIXED], 1)] == ["P2"]


def test_fewer_products_than_k_returns_all_and_empty_makes_no_call():
    r, e = retriever()
    assert len(r.top_k("주식", [BOND], 10)) == 1
    before = len(e.calls)
    assert r.top_k("주식", [], 10) == []
    assert len(e.calls) == before


def test_ties_keep_input_order():
    r, _ = retriever()
    assert [p.product_id for p in r.top_k("예금", [STOCK, BOND, MIXED], 3)] == ["P3", "P1", "P2"]


def test_same_query_embeds_once():
    r, e = retriever()
    before = len(e.calls)
    r.top_k("주식", ALL, 1)
    r.top_k("주식", [BOND], 1)
    assert len(e.calls) == before + 1


def test_product_missing_from_index_raises():
    r, _ = retriever([BOND])
    with pytest.raises(SearchError, match="색인에 없는 상품이 1개"):
        r.top_k("주식", [BOND, STOCK], 2)


def test_save_and_load_roundtrip(tmp_path):
    e = FakeEmbedder(["채권", "주식"])
    index = build_index(ALL, e)
    index.save(tmp_path / "i.npz")
    loaded = load_index(tmp_path / "i.npz")
    assert (loaded.model, loaded.ids) == ("fake", ["P1", "P2", "P3"])
    assert loaded.vectors.dtype == np.float32
    assert np.allclose(loaded.vectors, index.vectors)
    assert np.allclose(np.linalg.norm(loaded.vectors, axis=1), 1.0)


def test_missing_file_and_model_mismatch():
    with pytest.raises(SearchError, match="색인 파일이 없습니다"):
        load_index(Path("no-such.npz"))
    other = FakeEmbedder(["채권"])
    other.model = "other"
    with pytest.raises(SearchError, match="다릅니다"):
        Retriever(build_index(ALL, FakeEmbedder(["채권"])), other)


def test_corrupt_index_is_rejected():
    e = FakeEmbedder(["채권", "주식"])
    index = build_index(ALL, e)
    index.ids = index.ids[:-1]
    with pytest.raises(SearchError, match="색인 파일이 손상됐습니다"):
        Retriever(index, e)


def test_plus_adds_one_product_and_leaves_the_original_alone():
    embedder = FakeEmbedder(["채권", "예금"])
    fund = Product(product_id="A", category="증권", product_type="채권형", product_name="가상 채권 펀드", company="", risk_grade=5, description="채권에 투자한다.")
    deposit = Product(product_id="NEW-1", category="예금", product_type="정기예금", product_name="가상 예금", company="", principal_protected=True, description="예금 이자를 준다.")
    first = Retriever(build_index([fund], embedder), embedder)
    second = first.plus(deposit)
    assert [p.product_id for p in second.top_k("예금", [fund, deposit], 2)] == ["NEW-1", "A"]
    with pytest.raises(SearchError):
        first.check_covers([deposit])

