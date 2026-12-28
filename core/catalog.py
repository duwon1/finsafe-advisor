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


# 클래스 코드: 대문자 1~2자+소문자 0~2자, 또는 PRS. H와 UH는 환헤지 표시라 코드가 아니다.
_CODE = r"(?!U?H(?![A-Za-z]))(?:PRS|[A-Z]{1,2}[a-z]{0,2})(?![A-Za-z])"
_PREFIX = r"(?:종류|클래스|[Cc]lass)?"
# 괄호 안 내용이 (접두어와 여는 괄호를 건너뛰고) 클래스 코드로 시작하는지. 괄호 안에서는 소문자 1~2자도 코드다.
_PAREN_CODE = re.compile(_PREFIX + r"\(*(?:" + _CODE + r"|(?!U?H(?![A-Za-z]))[a-z]{1,2}(?![A-Za-z]))")
_BARE_CODE = re.compile(r"(?<![A-Za-z0-9])" + _PREFIX + _CODE + r"\d*(?:-[A-Za-z0-9]{1,5})?$")
_CHANNEL_WORDS = ("온라인", "오프라인", "디폴트옵션")


def _final_group_start(text: str) -> int | None:
    """text가 ')'로 끝날 때 짝이 맞는 '('의 위치. 짝이 안 맞으면 None."""
    if not text.endswith(")"):
        return None
    depth = 0
    for i in range(len(text) - 1, -1, -1):
        if text[i] == ")":
            depth += 1
        elif text[i] == "(":
            depth -= 1
            if depth == 0:
                return i
    return None


def fund_family(name: str) -> str:
    """같은 펀드의 클래스(A, C-e, (C-P2(퇴직연금)) 등)를 한 묶음으로 보는 이름. 이름 끝의 클래스 표기 하나만 지운다."""
    text = re.sub(r"\s+", " ", name).strip()
    start = _final_group_start(text)
    if start is not None:
        content = text[start + 1:-1]
        if _PAREN_CODE.match(content) or any(w in content for w in _CHANNEL_WORDS):
            text = text[:start]
    else:
        text = _BARE_CODE.sub("", text, count=1)
    return normalize_name(text)


PAST_RETURN = "지난 수익률"
# 추천에는 쓰지 않고 물음에 답할 때만 읽는 칸. 값은 자료에 적힌 그대로 보여 준다
_DETAILS = {"maturity_type": "만기", "liquidity_conditions": "중도해지", "payment_type": "돈 넣는 방식", "loss_rate": "최대 손실률",
            "tax_type": "세금 혜택 유무", "income_rate": PAST_RETURN}
_NOTES = {"payment_type": " (일시납은 처음에 한 번에 넣기, 추가납입은 나중에 더 넣기)"}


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
        details={label: value + _NOTES.get(field, "") for field, label in _DETAILS.items() if (value := (record.get(field) or "").strip())},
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
