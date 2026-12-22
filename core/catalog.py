# 실제 데이터 모양은 2026-12-21에 집계로 확인했다.
import hashlib
import json
import os
import re
from pathlib import Path

from core.models import Product


def aihub_data_dir() -> Path:
    """AI Hub 데이터 폴더(Training, Validation이 바로 아래에 있는 폴더)를 환경 변수에서 읽는다."""
    value = os.environ.get("AIHUB_DATA_DIR")
    if not value:
        raise RuntimeError("AIHUB_DATA_DIR 환경 변수가 필요합니다")
    return Path(value)


def normalize_name(name: str) -> str:
    """상품 이름의 공백을 모두 지운다. 이름이 같은지 비교할 때 쓴다."""
    return re.sub(r"\s+", "", name)


# 이름 끝의 클래스 표기 하나. 바로 앞이 영문자나 숫자면 표기가 아니고, H/UH는 환헤지 표시라 남긴다.
_SHARE_CLASS = re.compile(
    r"(?<![A-Za-z0-9])\(?(?:종류|클래스|[Cc]lass)?(?!U?H\)?$)[A-Z]{1,2}\d?[a-z]?(?:-[A-Za-z0-9]{1,5})?\)?$"
)


def fund_family(name: str) -> str:
    """같은 펀드의 클래스(A, C-e 등)를 한 묶음으로 보는 이름. 이름 끝의 클래스 표기 하나만 지운다."""
    return _SHARE_CLASS.sub("", normalize_name(name), count=1)


def _to_product(path: Path, record: dict) -> Product:
    label = record["risk_grade"]
    grade = re.search(r"[1-6]", label)
    return Product(
        product_id="S-" + hashlib.sha1(path.stem.encode("utf-8")).hexdigest()[:10],
        category="증권",
        product_type=record["product_type"],
        product_name=record["product_name"].strip(),
        company="",
        risk_grade=int(grade.group()) if grade else None,
        risk_label=label,
        principal_protected=record.get("protected_type") == "원금 보장형",
        description=record["investment_strategy"],
    )


def load_aihub_securities(data_dir: Path) -> list[Product]:
    """원천 데이터 폴더에서 증권 상품을 읽어 product_id 순으로 돌려준다. 보험 파일(risk_grade 없음)은 건너뛴다."""
    root = data_dir / "Training" / "01.원천데이터"
    if not root.is_dir():
        raise FileNotFoundError(f"원천 데이터 폴더를 찾을 수 없습니다: {root}")
    products: dict[str, Product] = {}
    for path in root.rglob("*.json"):
        record = json.loads(path.read_text(encoding="utf-8-sig"))
        if "risk_grade" not in record:
            continue
        product = _to_product(path, record)
        if product.product_id in products:
            raise ValueError(f"상품 ID가 겹칩니다: {product.product_id}")
        products[product.product_id] = product
    return [products[pid] for pid in sorted(products)]
