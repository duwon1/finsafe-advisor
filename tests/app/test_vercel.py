"""버셀이 켜는 서버(app/vercel.py). 불러오는 것이 곧 켜는 것이라, 설정을 바꿔 가며 새로 불러온다."""
import importlib
import json
import sys
import tomllib
from pathlib import Path

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from test_web import DEPOSIT  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
LOGIN = {"SUPABASE_URL": "https://abc.supabase.co", "SUPABASE_PUBLISHABLE_KEY": "sb_publishable_test", "GOOGLE_CLIENT_ID": "1-a.apps.googleusercontent.com"}


@pytest.fixture
def start(monkeypatch):
    def build(**env):
        for name in (*LOGIN, "SITE_URL", "OLLAMA_HOST", "OLLAMA_API_KEY"):
            monkeypatch.delenv(name, raising=False)
        for name, value in {"VERCEL_PROJECT_PRODUCTION_URL": "finsafe.example.app", **env}.items():
            monkeypatch.setenv(name, value)
        monkeypatch.delitem(sys.modules, "app.vercel", raising=False)
        return importlib.import_module("app.vercel").app
    return build


def test_it_does_not_start_without_the_google_settings(start):
    """설정이 없을 때의 로그인은 비밀번호가 저장소에 적힌 연습 계정이다. 인터넷에 열리면 안 된다."""
    with pytest.raises(SystemExit, match="SUPABASE_URL"):
        start()


def test_google_brings_people_back_to_the_public_address(start):
    client = TestClient(start(**LOGIN), base_url="https://finsafe.example.app")
    assert "Google" in client.get("/login").text and client.get("/api/demo").status_code == 404
    went = client.get("/auth/google", follow_redirects=False)
    assert "redirect_uri=https%3A%2F%2Ffinsafe.example.app%2Fauth%2Fcallback" in went.headers["location"]
    assert "secure" in went.headers["set-cookie"].lower()


def test_the_demo_button_is_there_when_the_laptop_is(start):
    assert 'href="/demo"' not in TestClient(start(**LOGIN)).get("/").text
    client = TestClient(start(**LOGIN, OLLAMA_HOST="http://127.0.0.1:1", OLLAMA_API_KEY="k" * 43), base_url="https://finsafe.example.app")
    assert 'href="/demo"' in client.get("/").text and client.get("/demo").status_code == 503   # 노트북이 꺼져 있다


def test_nobody_can_add_products_there(start):
    """발표할 때만 쓰는 기능이다."""
    assert TestClient(start(**LOGIN)).post("/api/chat/product", json=DEPOSIT).status_code == 404


def test_the_deploy_settings_name_this_server_and_leave_out_nothing_it_reads():
    settings = json.loads((ROOT / "vercel.json").read_text(encoding="utf-8"))
    entry = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["vercel"]["entrypoint"]
    assert entry == "app.vercel:app" and settings["regions"] == ["icn1"]   # 회원 정보가 서울에 있다
    left_out = settings["functions"]["app/vercel.py"]["excludeFiles"].strip("{}").split(",")
    assert all((ROOT / folder.split("/")[0]).is_dir() for folder in left_out)
    assert not {folder.split("/")[0] for folder in left_out} & {"app", "core", "agents", "rules", "search", "fixtures"}
