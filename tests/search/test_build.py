import json

import pytest

from search.build import main, open_retriever
from search.embedder import FakeEmbedder, SearchError
from search.index import Retriever, load_index

SEC = {"product_name": "가짜 채권 펀드", "product_type": "채권형", "risk_grade": "5등급(낮은위험)",
       "protected_type": "원금 비보장형", "investment_strategy": "국공채에 70% 이상 투자한다. 채권"}


def write(root, stem, record):
    d = root / "Training" / "01.원천데이터" / "TS_1.상품_1.증권_02.채권형"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{stem}.json").write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8-sig")


def make_data(tmp_path):
    write(tmp_path, "증권_02_가짜 채권 펀드", SEC)
    write(tmp_path, "증권_02_가짜 주식 펀드", {**SEC, "product_name": "가짜 주식 펀드"})


def test_main_builds_index_and_prints_only_counts(tmp_path, monkeypatch, capsys):
    make_data(tmp_path)
    monkeypatch.setenv("AIHUB_DATA_DIR", str(tmp_path))
    out = tmp_path / "index.npz"
    assert main(["--out", str(out)], embedder=FakeEmbedder(["채권"])) == 0
    text = capsys.readouterr().out
    assert text.startswith("상품 2개, 1차원, ")
    assert text.rstrip().endswith("모델 fake") and text.count("\n") == 1
    assert "가짜" not in text and "채권 펀드" not in text
    assert len(load_index(out).ids) == 2


def test_main_uses_product_index_path_env(tmp_path, monkeypatch):
    make_data(tmp_path)
    monkeypatch.setenv("AIHUB_DATA_DIR", str(tmp_path))
    out = tmp_path / "env.npz"
    monkeypatch.setenv("PRODUCT_INDEX_PATH", str(out))
    assert main([], embedder=FakeEmbedder(["채권"])) == 0
    assert len(load_index(out).ids) == 2


def test_main_without_out_returns_2(monkeypatch, capsys):
    monkeypatch.delenv("PRODUCT_INDEX_PATH", raising=False)
    assert main([], embedder=FakeEmbedder(["채권"])) == 2
    assert "PRODUCT_INDEX_PATH 환경 변수나 --out이 필요합니다" in capsys.readouterr().err


def test_main_rejects_path_without_npz(tmp_path, monkeypatch, capsys):
    make_data(tmp_path)
    monkeypatch.setenv("AIHUB_DATA_DIR", str(tmp_path))
    out = tmp_path / "index"
    assert main(["--out", str(out)], embedder=FakeEmbedder(["채권"])) == 2
    assert "색인 파일 이름은 .npz로 끝나야 합니다" in capsys.readouterr().err
    assert list(tmp_path.glob("index*")) == []


def test_open_retriever_returns_products_and_retriever(tmp_path, monkeypatch):
    make_data(tmp_path)
    monkeypatch.setenv("AIHUB_DATA_DIR", str(tmp_path))
    out = tmp_path / "index.npz"
    embedder = FakeEmbedder(["채권"])
    assert main(["--out", str(out)], embedder=embedder) == 0
    monkeypatch.setenv("PRODUCT_INDEX_PATH", str(out))
    products, retriever = open_retriever(embedder=embedder)
    assert len(products) == 2
    assert isinstance(retriever, Retriever)


def test_open_retriever_rejects_stale_index(tmp_path, monkeypatch):
    write(tmp_path, "증권_02_가짜 채권 펀드", SEC)
    monkeypatch.setenv("AIHUB_DATA_DIR", str(tmp_path))
    out = tmp_path / "index.npz"
    embedder = FakeEmbedder(["채권"])
    assert main(["--out", str(out)], embedder=embedder) == 0
    write(tmp_path, "증권_02_가짜 주식 펀드", {**SEC, "product_name": "가짜 주식 펀드"})
    monkeypatch.setenv("PRODUCT_INDEX_PATH", str(out))
    with pytest.raises(SearchError, match="색인에 없는 상품이 1개"):
        open_retriever(embedder=embedder)
