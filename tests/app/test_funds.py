"""푸터와 이용 안내(/notice), 수록 펀드 찾기(/funds). AI가 쓰는 상품 목록이 그대로 나오고, 보여 줄 수 없는 자료는 나가지 않는다."""
import re

import pytest
from fastapi.testclient import TestClient

from app import door, web
from app.catalog import DISCLOSED_NOTE, FICTIONAL_NOTE, REAL_NOTE, Catalog, open_catalog
from core.models import Product

FUND = Product(product_id="D-1", category="증권", product_type="채권형", product_name="국공채 1호", company="하나자산운용", risk_grade=5, description="국채에 투자합니다.")
DEPOSIT = Product(product_id="D-2", category="예금", product_type="정기예금", product_name="정기예금", company="하나은행", description="예금입니다.")


def client(catalog=None):
    return TestClient(web.create_app(catalog=catalog, door=door.PasswordDoor()))


def test_the_funds_the_ai_uses_are_listed_without_signing_in():
    got = client(Catalog([FUND, DEPOSIT], None, DISCLOSED_NOTE, listed=True)).get("/api/funds")
    assert got.status_code == 200
    assert got.json() == {"note": DISCLOSED_NOTE, "funds": [{"name": "국공채 1호", "company": "하나자산운용", "kind": "채권형", "grade": 5}]}   # 예금은 펀드가 아니다


def test_a_new_catalog_changes_the_list():
    """따로 적어 둔 목록이면 상품을 바꿨을 때 어긋난다."""
    other = FUND.model_copy(update={"product_name": "국공채 2호"})
    assert [f["name"] for f in client(Catalog([other], None, DISCLOSED_NOTE, listed=True)).get("/api/funds").json()["funds"]] == ["국공채 2호"]


def test_products_of_ai_hub_are_never_listed(monkeypatch):
    """승인받지 않은 사람에게 보여 줄 수 없는 자료다. 로그인 없이 여는 화면에 나오면 안 된다."""
    monkeypatch.delenv("PRODUCT_FILE", raising=False)
    monkeypatch.setenv("PRODUCT_INDEX_PATH", "색인.npz")
    monkeypatch.setattr("app.catalog.open_retriever", lambda embedder: ([FUND], "검색기"))
    got = client(open_catalog()).get("/api/funds")
    assert got.json() == {"note": REAL_NOTE, "funds": []} and FUND.product_name not in got.text


def test_a_catalog_is_not_listed_unless_it_says_so():
    """새 상품 자료를 이을 때 적는 것을 잊어도 새지 않는다."""
    assert client(Catalog([FUND], None, REAL_NOTE)).get("/api/funds").json()["funds"] == []


def test_the_page_opens_without_signing_in():
    page = client().get("/funds")
    assert page.status_code == 200 and "수록 펀드 찾기" in page.text and '<link rel="preload" href="/api/funds" as="fetch" crossorigin>' in page.text


@pytest.mark.parametrize("path", ["/", "/privacy", "/notice", "/funds"])
def test_the_footer_leads_to_the_list_and_the_notices(path):
    page = client().get(path).text
    foot = re.search('<footer class="site-foot">.*</footer>', page, re.S)[0]
    assert {"/funds", "/notice", "/privacy"} <= set(re.findall('href="([^"]+)"', foot))
    for words in ("예금자보호법에 따라 보호되지 않으며", "원금 손실", "금융회사가 아니며", "개인이 만들어 운영합니다"):
        assert words in foot
    assert len(re.sub("<[^>]+>", "", foot)) < 250   # 길어지면 이용 안내로 옮긴다 (작성자 결정 2026-12-29)


def test_the_notice_credits_the_data_the_ai_learned_from():
    """AI Hub의 이용정책: 데이터로 만든 것에도 데이터의 이름, AI Hub, 한국지능정보사회진흥원의 사업 결과임을 밝힌다."""
    page = client().get("/notice").text
    for words in ("과거 수익률", "투자설명서", "금융상품·서비스 및 소비자 특성 데이터", "aihub.or.kr", "한국지능정보사회진흥원"):
        assert words in page


@pytest.mark.parametrize("path", ["/notice", "/funds"])
def test_we_claim_nothing_we_do_not_have(path):
    """실제 금융회사의 푸터에는 있지만 우리에게는 없는 것들이다."""
    assert not re.search("사업자|대표이사|준법감시인|심사필|고객센터|금융투자업 등록", client().get(path).text)


@pytest.mark.parametrize("path", ["/", "/privacy", "/notice"])
def test_the_footer_says_where_the_products_come_from(path):
    assert FICTIONAL_NOTE in client().get(path).text
    page = client(Catalog([FUND], None, DISCLOSED_NOTE, listed=True)).get(path).text
    assert DISCLOSED_NOTE in page and FICTIONAL_NOTE not in page


def test_the_list_never_says_the_wrong_source_while_it_loads():
    """출처는 목록과 함께 온다. HTML에 미리 적어 두면 실제 펀드에도 "실제로 판매하는 상품이 아닙니다"가 잠깐 보인다."""
    assert FICTIONAL_NOTE not in client().get("/funds").text


@pytest.mark.parametrize("name", ["login", "signin", "profile", "survey", "chat"])
def test_screens_for_one_task_have_no_footer(name):
    assert 'class="site-foot"' not in client().get(f"/static/{name}.html").text
