"""로그인하는 문(app/door.py)을 고르고, 설정을 읽는 것. 문이 하는 일은 test_web.py와 test_web_google.py에서 화면까지 이어서 본다."""
import base64
import hashlib
import json
from datetime import datetime, timezone
from urllib.parse import parse_qs, urlsplit

import pytest

pytest.importorskip("httpx")

from app import door as d  # noqa: E402
from app.settings import load_env  # noqa: E402

NAMES = ("SUPABASE_URL", "SUPABASE_PUBLISHABLE_KEY", "SITE_URL", "UI_PORT", "GOOGLE_CLIENT_ID")


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    for name in NAMES:
        monkeypatch.setenv(name, "x")   # 끝나면 되돌리게
        monkeypatch.delenv(name)


def old_key(role):
    return ".".join(["h", base64.urlsafe_b64encode(json.dumps({"role": role}).encode()).decode().rstrip("="), "s"])


def test_without_settings_the_old_login_opens():
    assert d.open_door().kind == "password"


def test_with_settings_google_opens(monkeypatch):
    monkeypatch.setenv("SUPABASE_URL", "https://a.supabase.co")
    monkeypatch.setenv("SUPABASE_PUBLISHABLE_KEY", "sb_publishable_a")
    monkeypatch.setenv("GOOGLE_CLIENT_ID", "1-a")
    door = d.open_door()
    assert (door.kind, door.client_id, door.site, door.secure) == ("google", "1-a", "http://localhost:7860", False)
    monkeypatch.setenv("SITE_URL", "https://finsafe.example/")
    door = d.open_door()
    assert (door.site, door.secure) == ("https://finsafe.example", True)


@pytest.mark.parametrize("url, key, client, words", [
    ("https://a.supabase.co", None, "1-a", "SUPABASE_PUBLISHABLE_KEY"),
    (None, "sb_publishable_a", "1-a", "SUPABASE_URL"),
    ("https://a.supabase.co", "sb_publishable_a", None, "GOOGLE_CLIENT_ID"),
    (None, None, "1-a", "SUPABASE_URL, SUPABASE_PUBLISHABLE_KEY"),
    ("https://a.supabase.co", "sb_secret_a", "1-a", "관리자"),
    ("https://a.supabase.co", old_key("service_role"), "1-a", "관리자"),
])
def test_half_or_wrong_settings_stop_the_start(monkeypatch, url, key, client, words):
    """하나만 적었을 때 조용히 예전 로그인으로 켜지면, 인터넷에 체험용 계정이 열린다. 관리자 열쇠는 "내 줄만" 규칙을 건너뛴다."""
    for name, value in (("SUPABASE_URL", url), ("SUPABASE_PUBLISHABLE_KEY", key), ("GOOGLE_CLIENT_ID", client)):
        if value:
            monkeypatch.setenv(name, value)
    with pytest.raises(SystemExit) as stop:
        d.open_door()
    assert words in str(stop.value) and (key is None or key not in str(stop.value))   # 열쇠를 화면에 찍지 않는다


def test_an_old_public_key_is_fine(monkeypatch):
    monkeypatch.setenv("SUPABASE_URL", "https://a.supabase.co")
    monkeypatch.setenv("SUPABASE_PUBLISHABLE_KEY", old_key("anon"))
    monkeypatch.setenv("GOOGLE_CLIENT_ID", "1-a")
    assert d.open_door().kind == "google"


def test_the_google_address_carries_only_the_mixed_random_value():
    """구글에는 섞은 값만 보이고, 원래 값은 이 브라우저의 쿠키에만 있다."""
    url = urlsplit(d.google_address("1-a", "raw", "https://b/auth/callback"))
    assert f"{url.scheme}://{url.netloc}{url.path}" == "https://accounts.google.com/o/oauth2/v2/auth"
    assert parse_qs(url.query) == {"client_id": ["1-a"], "redirect_uri": ["https://b/auth/callback"], "response_type": ["id_token"], "scope": ["openid email profile"],
                                   "nonce": [hashlib.sha256(b"raw").hexdigest()], "prompt": ["select_account"]}


def test_today_is_the_day_in_korea(monkeypatch):
    """버셀의 시계는 UTC다. 한국의 아침 8시는 거기서 전날이다."""
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 12, 27, 23, 0, tzinfo=timezone.utc).astimezone(tz)
    monkeypatch.setattr(d, "datetime", Clock)
    assert d.today().isoformat() == "2026-12-28"


def test_settings_come_from_the_file_but_never_replace_what_is_already_set(tmp_path, monkeypatch):
    file = tmp_path / ".env"
    file.write_text('\ufeff# 설명\nSUPABASE_URL=https://a.supabase.co\n\nSUPABASE_PUBLISHABLE_KEY = "sb_a=b"  \nSITE_URL=\nUI_PORT=1\n', encoding="utf-8")
    monkeypatch.setenv("UI_PORT", "7999")
    load_env(file)
    assert [d.os.environ.get(name) for name in NAMES] == ["https://a.supabase.co", "sb_a=b", None, "7999", None]
    load_env(tmp_path / "없음")
