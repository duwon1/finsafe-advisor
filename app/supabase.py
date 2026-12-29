"""Supabase에 로그인과 회원 정보를 맡긴다. 필요한 요청이 몇 개뿐이라 라이브러리 없이 부른다.

로그인은 구글이 서명한 ID 토큰을 내고 확인받는다(https://supabase.com/docs/guides/auth/social-login/auth-google). 표는 언제나 회원의 토큰으로 읽고 쓴다.
관리자 열쇠를 갖지 않으므로, 서버가 틀려도 데이터베이스의 "내 줄만" 규칙(supabase/schema.sql)을 넘지 못한다.
"""
import base64
import json

import httpx
from pydantic import BaseModel

TIMEOUT = 10   # 초


class SignedOut(Exception):
    """로그인이 끝났거나 맞지 않는다. 다시 로그인해야 한다."""


class Unreachable(Exception):
    """지금 회원 정보를 쓸 수 없다. 로그인이 끝난 것과 다르다."""


class Conflict(Exception):
    """같은 번호의 줄이 이미 있다."""


class Tokens(BaseModel):
    access: str    # 1시간쯤 쓰는 것
    refresh: str   # 새로 받을 때 한 번 쓰는 것


def claims(access: str) -> dict:
    """토큰에 적힌 것. 서명은 보지 않는다. 진짜인지는 표를 읽을 때 Supabase가 가린다."""
    try:
        part = access.split(".")[1]
        found = json.loads(base64.urlsafe_b64decode(part + "=" * (-len(part) % 4)))
        return found if isinstance(found, dict) else {}
    except (IndexError, ValueError):
        return {}


def _without_nul(value):
    if isinstance(value, str):
        return value.replace("\x00", "")
    if isinstance(value, dict):
        return {key: _without_nul(item) for key, item in value.items()}
    return [_without_nul(item) for item in value] if isinstance(value, list) else value


class Supabase:
    def __init__(self, url: str, key: str, http: httpx.Client | None = None):
        self.url, self.key, self.http = url.rstrip("/"), key, http or httpx.Client(timeout=TIMEOUT)

    # ---- 로그인 ----

    def sign_in(self, id_token: str, nonce: str) -> Tokens:
        """구글의 ID 토큰이 진짜인지, 우리 앱의 것인지, nonce가 맞는지는 Supabase가 본다."""
        return self._tokens("id_token", {"provider": "google", "id_token": id_token, "nonce": nonce})

    def refresh(self, token: str) -> Tokens:
        return self._tokens("refresh_token", {"refresh_token": token})

    def sign_out(self, access: str) -> None:
        self._send("POST", "/auth/v1/logout", access, params={"scope": "local"})

    def _tokens(self, kind: str, body: dict) -> Tokens:
        try:
            got = self._send("POST", "/auth/v1/token", params={"grant_type": kind}, json=body, refused=SignedOut).json()
        except Conflict:   # 새 열쇠를 달라는 요청이 한꺼번에 몰렸다. 로그인이 끝난 것이 아니다
            raise Unreachable(409) from None
        return Tokens(access=got["access_token"], refresh=got["refresh_token"])

    # ---- 표 ----

    def read(self, access: str, table: str, **query: str) -> list[dict]:
        return self._send("GET", f"/rest/v1/{table}", access, params=query).json()

    def insert(self, access: str, table: str, row: dict, replace: bool = False) -> None:
        self._send("POST", f"/rest/v1/{table}", access, json=row, prefer="resolution=merge-duplicates" if replace else "")

    def change(self, access: str, table: str, values: dict, select: str, **where: str) -> list[dict]:
        """고친 줄에서 select의 칸만 돌려준다. 맞는 줄이 없으면 빈 목록이다."""
        return self._send("PATCH", f"/rest/v1/{table}", access, params={**where, "select": select}, json=values, prefer="return=representation").json()

    def remove(self, access: str, table: str, select: str, **where: str) -> list[dict]:
        """지운 줄에서 select의 칸만 돌려준다. 맞는 줄이 없으면 빈 목록이다."""
        return self._send("DELETE", f"/rest/v1/{table}", access, params={**where, "select": select}, prefer="return=representation").json()

    def call(self, access: str, function: str):
        response = self._send("POST", f"/rest/v1/rpc/{function}", access)
        return response.json() if response.content else None   # 돌려줄 것이 없는 함수는 빈 답이 온다

    def _send(self, method: str, path: str, access: str | None = None, prefer: str = "", refused: type[Exception] = Unreachable, **more) -> httpx.Response:
        if "json" in more:   # PostgreSQL은 NUL 글자를 받지 않는다. 고객의 말에 섞여 오면 뺀다
            more["json"] = _without_nul(more["json"])
        headers = {"apikey": self.key, **({"Authorization": f"Bearer {access}"} if access else {}), **({"Prefer": prefer} if prefer else {})}
        try:
            response = self.http.request(method, self.url + path, headers=headers, **more)
        except httpx.HTTPError as error:
            raise Unreachable(type(error).__name__) from None
        status = response.status_code
        if status < 400:
            return response
        if status == 401:
            raise SignedOut(status, response.text[:200])
        if status == 409:
            raise Conflict
        if status >= 500 or status == 429:
            raise Unreachable(status)
        raise refused(status, response.text[:200])   # 표가 없거나(404) 규칙에 막혔다(403). 코드를 바꾸는 요청이면 로그인이 맞지 않는 것이다
