import json

from app.accounts import ACCOUNTS_PATH, demo_accounts, hash_password, sign_in
from core.fixtures import load_customers


def test_each_demo_account_opens_its_own_customer():
    demo = demo_accounts()
    assert [sign_in(a["login_id"], a["password"]) for a in demo] == [c.customer_id for c in load_customers()]


def test_wrong_password_and_unknown_id_look_the_same():
    login_id = demo_accounts()[0]["login_id"]
    assert sign_in(login_id, "틀린 비밀번호") is None and sign_in("없는아이디", "틀린 비밀번호") is None and sign_in(login_id, "") is None
    assert sign_in("없는아이디", demo_accounts()[0]["password"]) is None


def test_accounts_keep_only_the_hash():
    data = json.loads(ACCOUNTS_PATH.read_text(encoding="utf-8"))
    assert all(data["demo_password"] not in a["password_hash"] for a in data["accounts"])
    assert len({a["password_hash"] for a in data["accounts"]}) == len(data["accounts"])   # 소금이 저마다 달라 같은 비밀번호도 다르게 남는다


def test_same_password_hashes_differently_each_time():
    assert hash_password("가") != hash_password("가")
