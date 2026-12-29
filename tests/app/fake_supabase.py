"""기억을 가진 가짜 Supabase. 로그인(구글의 ID 토큰, 토큰의 만료와 교체)과 표 두 개를 진짜와 같은 규칙으로 흉내 낸다.

요청의 모양은 공식 문서와 supabase-js의 코드(2026-12-27 확인)를 따른다. 표의 "내 줄만" 규칙은 tests/supabase에서 진짜 PostgreSQL로 따로 시험한다.
"""
import base64
import hashlib
import json
import re
import time
from datetime import datetime
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

import httpx

URL, KEY, CLIENT = "https://fake.supabase.co", "sb_publishable_fake", "1-fake.apps.googleusercontent.com"


def _part(data: dict) -> str:
    return base64.urlsafe_b64encode(json.dumps(data).encode()).decode().rstrip("=")


class FakeSupabase:
    def __init__(self):
        self.users: dict[str, dict] = {}       # 회원 번호 → 이름
        self.id_tokens: dict[str, tuple] = {}  # 구글이 서명한 ID 토큰 → (회원, 받을 앱의 번호, 섞은 무작위 값)
        self.access: dict[str, tuple] = {}     # 접근 토큰 → (회원, 끝나는 때)
        self.refresh_tokens: dict[str, str] = {}
        self.used: dict[str, tuple] = {}       # 바꾼 토큰 → (회원, 바꾼 때)
        self.reuse = 10        # 바꾼 토큰을 다시 받아 주는 시간(초)
        self.tables = {"profiles": [], "talks": []}
        self.requests: list[httpx.Request] = []
        self.life = 3600       # 접근 토큰의 수명(초)
        self.skip_nonce = False   # Supabase 화면의 "Skip nonce checks"
        self.enough = False    # 켜면 오늘 쓸 수 있는 횟수를 다 쓴 것이다
        self.counted = 0       # 이용 횟수를 센 번수
        self.down = False      # 켜면 모든 요청이 실패한다
        self.lose = 0          # 표에 쓰는 요청 가운데 몇 번째의 대답을 잃을지. 일은 되었는데 대답만 끊긴 것이다
        self.http = httpx.Client(transport=httpx.MockTransport(self._answer))

    # ---- 구글 화면을 대신하는 것 ----

    def google(self, address: str, name: str = "김회원") -> str:
        """회원이 구글에서 확인을 마치면 돌아올 주소. ID 토큰은 # 뒤에 붙어서 서버로는 가지 않는다."""
        url = urlsplit(address)
        asked = {k: v[0] for k, v in parse_qs(url.query).items()}
        assert (url.netloc + url.path, asked["response_type"], asked["scope"]) == ("accounts.google.com/o/oauth2/v2/auth", "id_token", "openid email profile")
        assert re.fullmatch(r"[0-9a-f]{64}", asked["nonce"])
        member = next((uid for uid, user in self.users.items() if user["name"] == name), None) or str(uuid4())
        self.users[member] = {"name": name}
        token = ".".join([_part({"alg": "RS256"}), _part({"iss": "https://accounts.google.com", "aud": asked["client_id"], "nonce": asked["nonce"], "n": uuid4().hex}), "sig"])
        self.id_tokens[token] = (member, asked["client_id"], asked["nonce"])
        return f"{asked['redirect_uri']}#id_token={token}&authuser=0&prompt=none"

    # ---- 서버 ----

    def _tokens(self, member: str) -> httpx.Response:
        exp = int(time.time()) + self.life
        access = ".".join([_part({"alg": "ES256"}), _part({"sub": member, "exp": exp, "user_metadata": self.users[member], "n": uuid4().hex}), "sig"])
        refresh = uuid4().hex[:12]
        self.access[access], self.refresh_tokens[refresh] = (member, exp), member
        return httpx.Response(200, json={"access_token": access, "refresh_token": refresh, "expires_in": self.life, "token_type": "bearer", "user": {"id": member}})

    def _who(self, request: httpx.Request) -> str | None:
        member, exp = self.access.get(request.headers.get("authorization", "").removeprefix("Bearer "), (None, 0))
        return member if exp > time.time() else None   # 데이터베이스는 서명과 끝나는 때만 본다. 탈퇴한 회원의 토큰도 끝날 때까지 통한다

    def _answer(self, request: httpx.Request) -> httpx.Response:
        done = self._do(request)
        if self.lose and request.method in ("POST", "PATCH"):
            self.lose -= 1
            if not self.lose:
                raise httpx.ReadTimeout("대답이 끊김")
        return done

    def _do(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.down:
            raise httpx.ConnectError("닿지 않음")
        path, query = request.url.path, dict(request.url.params)
        assert request.headers["apikey"] == KEY
        body = json.loads(request.content) if request.content else None
        if path == "/auth/v1/token":
            if query["grant_type"] == "id_token":   # github.com/supabase/auth의 internal/api/token_oidc.go와 같은 차례
                member, audience, mixed = self.id_tokens.get(body["id_token"], (None, None, None))
                if body["provider"] != "google" or member is None or audience != CLIENT:
                    return httpx.Response(400, json={"error": "invalid request", "error_description": "Unacceptable audience in id_token"})
                if self.skip_nonce:
                    return self._tokens(member)
                if bool(mixed) != bool(body.get("nonce")) or mixed and hashlib.sha256(body["nonce"].encode()).hexdigest() != mixed:
                    return httpx.Response(400, json={"error": "invalid nonce", "error_description": "Nonces mismatch"})
                return self._tokens(member)
            token, now = body["refresh_token"], time.time()
            if token in self.refresh_tokens:
                member = self.refresh_tokens.pop(token)
                self.used[token] = (member, now)
            else:
                member, at = self.used.get(token, (None, 0))
                member = member if now - at < self.reuse else None
            return self._tokens(member) if member in self.users else httpx.Response(400, json={"error_code": "refresh_token_not_found"})
        member = self._who(request)
        if member is None:
            return httpx.Response(401, json={"code": "PGRST303", "message": "JWT expired"})
        if path == "/auth/v1/logout" and member not in self.users:
            return httpx.Response(403, json={"error_code": "user_not_found"})
        if path == "/auth/v1/logout":
            self.refresh_tokens = {t: m for t, m in self.refresh_tokens.items() if m != member}
            self.used = {t: used for t, used in self.used.items() if used[0] != member}
            return httpx.Response(204)
        if path == "/rest/v1/rpc/delete_me":
            self.users.pop(member, None)
            for name, rows in self.tables.items():
                self.tables[name] = [r for r in rows if r["user_id"] != member]
            return httpx.Response(204)
        if path == "/rest/v1/rpc/count_use":
            self.counted += not self.enough
            return httpx.Response(200, json=not self.enough)
        table = path.removeprefix("/rest/v1/")
        rows, key = self.tables[table], {"profiles": "user_id", "talks": "chat_id"}[table]
        if request.method == "POST":
            row = {"user_id": member, "busy_until": None, "pending": None, **body} if table == "talks" else {"user_id": member, **body}
            old = next((r for r in rows if r[key] == row[key]), None)
            if member not in self.users or row["user_id"] != member or old and "merge-duplicates" not in request.headers.get("prefer", ""):
                return httpx.Response(409, json={"code": "23505"})
            if old:
                old.update(row)
            else:
                rows.append(row)
            return httpx.Response(201)
        found = [r for r in rows if r["user_id"] == member and all(self._fits(r, k, v) for k, v in query.items() if k not in ("select", "order", "limit"))]
        if request.method == "PATCH":
            for row in found:
                row.update(body)
        if request.method == "DELETE":
            assert "chat_id" in query   # 조건 없이 보내면 자기 줄이 모두 지워진다
            self.tables[table] = [r for r in rows if r not in found]
        if "order" in query:
            assert query["order"] == "created_at.desc"
            found.sort(key=lambda r: r["created_at"], reverse=True)
        return httpx.Response(200, json=[{name: r.get(name) for name in query["select"].split(",")} for r in found[:int(query.get("limit", 1000))]])

    @staticmethod
    def _fits(row: dict, name: str, rule: str) -> bool:
        if name == "or":
            before = re.fullmatch(r'\(busy_until\.is\.null,busy_until\.lt\."([^"]+)"\)', rule)[1]
            return row["busy_until"] is None or datetime.fromisoformat(row["busy_until"]) < datetime.fromisoformat(before)
        op, _, value = rule.partition(".")
        return {"eq": lambda: str(row[name]) == value, "neq": lambda: str(row[name]) != value, "not": lambda: value == "is.null" and row[name] is not None}[op]()
