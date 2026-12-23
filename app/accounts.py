"""체험용 계정. 비밀번호는 scrypt로 바꾼 값만 견준다.

계정은 모두 가상 고객이고, 체험용 비밀번호는 로그인 화면에도 나온다. 실제로 쓰는 비밀번호를 여기에 넣지 않는다.
"""
import hashlib
import hmac
import json
import os

from core.fixtures import FIXTURES_DIR, load_customers

ACCOUNTS_PATH = FIXTURES_DIR / "accounts.json"


def _scrypt(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**14, r=8, p=1)


def hash_password(password: str) -> str:
    salt = os.urandom(16)
    return f"{salt.hex()}${_scrypt(password, salt).hex()}"


def _load() -> dict:
    return json.loads(ACCOUNTS_PATH.read_text(encoding="utf-8"))


def sign_in(login_id: str, password: str) -> str | None:
    """맞으면 고객 번호를 돌려준다. 없는 아이디여도 똑같이 계산해, 걸린 시간으로 아이디가 있는지 알 수 없게 한다."""
    accounts = {a["login_id"]: a for a in _load()["accounts"]}
    account = accounts.get(login_id) or next(iter(accounts.values()))
    salt, stored = account["password_hash"].split("$")
    same = hmac.compare_digest(_scrypt(password, bytes.fromhex(salt)), bytes.fromhex(stored))
    return account["customer_id"] if same and login_id in accounts else None


def demo_accounts() -> list[dict]:
    """로그인 화면의 체험용 고객."""
    data, customers = _load(), {c.customer_id: c for c in load_customers()}
    return [{"login_id": a["login_id"], "password": data["demo_password"], "label": customers[a["customer_id"]].label,
             "about": f"{customers[a['customer_id']].age} {customers[a['customer_id']].job}",
             "risk_type": customers[a["customer_id"]].risk_type} for a in data["accounts"]]
