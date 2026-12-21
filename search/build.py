"""상품 색인을 만드는 명령: python -m search.build [--out PATH]"""
import argparse
import os
import sys
import time
from pathlib import Path

from core.catalog import aihub_data_dir, load_aihub_securities
from core.models import Product
from search.embedder import Embedder, OllamaEmbedder
from search.index import Retriever, build_index, load_index


def main(argv: list[str] | None = None, embedder: Embedder | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m search.build")
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    out = args.out or os.environ.get("PRODUCT_INDEX_PATH")
    if not out:
        print("PRODUCT_INDEX_PATH 환경 변수나 --out이 필요합니다", file=sys.stderr)
        return 2
    if not out.endswith(".npz"):  # np.savez가 .npz를 몰래 붙여, 만든 파일을 못 찾게 된다
        print("색인 파일 이름은 .npz로 끝나야 합니다", file=sys.stderr)
        return 2
    products = load_aihub_securities(aihub_data_dir())
    embedder = embedder or OllamaEmbedder()
    started = time.perf_counter()
    index = build_index(products, embedder)
    index.save(Path(out))
    seconds = time.perf_counter() - started
    print(f"상품 {len(index.ids)}개, {index.vectors.shape[1]}차원, {seconds:.1f}초, 모델 {index.model}")
    return 0


def open_retriever(embedder: Embedder | None = None) -> tuple[list[Product], Retriever]:
    """AIHUB_DATA_DIR의 상품과 PRODUCT_INDEX_PATH의 색인으로 Retriever를 만든다."""
    path = os.environ.get("PRODUCT_INDEX_PATH")
    if not path:
        raise RuntimeError("PRODUCT_INDEX_PATH 환경 변수가 필요합니다")
    products = load_aihub_securities(aihub_data_dir())
    retriever = Retriever(load_index(Path(path)), embedder or OllamaEmbedder())
    retriever.check_covers(products)  # 낡은 색인은 첫 질문이 아니라 여기서 알린다
    return products, retriever


if __name__ == "__main__":
    sys.exit(main())
