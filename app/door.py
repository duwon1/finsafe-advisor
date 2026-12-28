"""로그인하는 문. 설정이 있으면 구글로 들어오고, 없으면 전부터 있던 아이디와 비밀번호로 들어온다.

들어온 사람은 Person 하나로 바뀐다. 상담 서버의 나머지는 어느 문으로 들어왔는지 모른다.
"""
import hashlib
import os
import secrets
import time
from contextlib import suppress
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from urllib.parse import urlencode, urlsplit

from fastapi import Request, Response
from fastapi.responses import RedirectResponse

from app.accounts import sign_in
from app.supabase import Conflict, SignedOut, Supabase, Tokens, Unreachable, claims
from app.talks import FileTalks, SupabaseTalks, Talks
from core.fixtures import get_customer
from core.models import Customer, RiskType

COOKIE = "finsafe_session"
VISITOR = "finsafe_visitor"     # 브라우저마다 다른 표. 계정을 여럿이 함께 쓰므로 지난 상담은 이것까지 같아야 보인다
ACCESS, REFRESH = "finsafe_access", "finsafe_refresh"
NONCE = "finsafe_nonce"         # 로그인을 시작한 브라우저인지 확인하는 무작위 값
GOOGLE = "https://accounts.google.com/o/oauth2/v2/auth"
MONTH = 30 * 24 * 60 * 60       # 초
MARGIN = 10 * 60                # 초. 답을 만드는 몇 분 사이에 열쇠가 끝나면 저장하지 못하므로 미리 바꾼다
KOREA = timezone(timedelta(hours=9))


@dataclass
class Person:
    customer: Customer
    talks: Talks


def today() -> date:
    """한국의 오늘. 버셀의 시계는 UTC다."""
    return datetime.now(KOREA).date()


def _mixed(nonce: str) -> str:
    return hashlib.sha256(nonce.encode()).hexdigest()


def google_address(client_id: str, nonce: str, back: str) -> str:
    """구글의 확인 화면. 구글에는 무작위 값을 섞은 것만 보내고, ID 토큰에 그것이 그대로 적혀 온다."""
    return f"{GOOGLE}?" + urlencode({"client_id": client_id, "redirect_uri": back, "response_type": "id_token", "scope": "openid email profile",
                                     "nonce": _mixed(nonce), "prompt": "select_account"})


class PasswordDoor:
    """체험용 계정 네 개. 누가 들어와 있는지는 서버의 메모리에만 둔다."""
    kind = "password"
    secure = False

    def __init__(self):
        self.sessions: dict[str, tuple[Customer, str]] = {}

    def who(self, request: Request) -> Person | None:
        found = self.sessions.get(request.cookies.get(COOKIE, ""))
        return Person(found[0], FileTalks(found[0].customer_id, found[1])) if found else None

    def sign_in(self, login_id: str, password: str, request: Request, response: Response) -> bool:
        customer_id = sign_in(login_id, password)
        if customer_id is None:
            return False
        self.sessions.pop(request.cookies.get(COOKIE, ""), None)
        token, visitor = secrets.token_urlsafe(32), request.cookies.get(VISITOR) or secrets.token_urlsafe(32)
        self.sessions[token] = (get_customer(customer_id), visitor)
        response.set_cookie(COOKIE, token, httponly=True, samesite="lax")
        response.set_cookie(VISITOR, visitor, max_age=MONTH, httponly=True, samesite="lax")
        return True

    def set_risk(self, request: Request, risk_type: RiskType) -> None:
        """다시 로그인하면 처음 성향으로 돌아간다."""
        token = request.cookies[COOKIE]
        customer, visitor = self.sessions[token]
        self.sessions[token] = (customer.model_copy(update={"risk_type": risk_type, "diagnosed_on": today()}), visitor)

    def count_use(self, request: Request) -> bool:
        return True   # 이 컴퓨터에서 혼자 쓴다

    def sign_out(self, request: Request, response: Response) -> None:
        self.sessions.pop(request.cookies.get(COOKIE, ""), None)
        response.delete_cookie(COOKIE)


class GoogleDoor:
    """구글이 확인해 준 사람을 Supabase에 내고 들어온다. 구글의 비밀번호(client secret)가 필요 없는 방식이다. 열쇠는 화면의 코드가 읽을 수 없는 쿠키에만 있고, 서버는 아무것도 기억하지 않는다."""
    kind = "google"

    def __init__(self, base: Supabase, client_id: str, site: str):
        self.base, self.client_id, self.site, self.secure = base, client_id, site.rstrip("/"), site.startswith("https:")

    def start(self, request: Request) -> Response:
        """구글로 보낸다. 쿠키는 주소마다 따로라서, 돌아올 주소로 먼저 옮긴 뒤에 시작한다."""
        if request.url.netloc != urlsplit(self.site).netloc and "moved" not in request.query_params:
            return RedirectResponse(f"{self.site}/auth/google?moved", 303)
        nonce = secrets.token_urlsafe(48)
        response = RedirectResponse(google_address(self.client_id, nonce, f"{self.site}/auth/callback"), 303)
        response.set_cookie(NONCE, nonce, max_age=600, path="/auth", httponly=True, samesite="lax", secure=self.secure)
        return response

    def arrive(self, request: Request, id_token: str, error: str) -> bool:
        """구글에서 돌아왔다. 로그인을 시작한 브라우저가 아니면 들어올 수 없다."""
        nonce = request.cookies.get(NONCE)
        try:
            if not nonce or not id_token:   # nonce가 없는데 물으면, nonce 없이 만든 남의 토큰이 통한다
                raise SignedOut(error or ("ID 토큰 없음" if nonce else "시작한 브라우저가 아님"))
            if claims(id_token).get("nonce") != _mixed(nonce):   # Supabase도 보지만, 거기 설정 하나로 꺼질 수 있어서 여기서도 본다
                raise SignedOut("다른 브라우저에서 시작한 로그인")
            request.state.keys = self.base.sign_in(id_token, nonce)   # 서명과 우리 앱의 것인지는 Supabase가 본다
        except (SignedOut, Unreachable) as error:   # 고객에게는 다시 해 달라고만 하고, 까닭은 서버에 남긴다
            print(f"로그인 오류: {error!r}")
            return False
        return True

    def who(self, request: Request) -> Person | None:
        for renew in (False, True):   # 아직 남은 줄 알았던 열쇠가 통하지 않으면 한 번 바꿔 본다
            access = self._access(request, renew)
            if access is None:
                return None
            with suppress(SignedOut):
                rows = self.base.read(access, "profiles", select="risk_type,diagnosed_on")
                about = claims(access)   # 방금 Supabase가 받아 준 토큰이라 적힌 것을 믿어도 된다
                names = about.get("user_metadata") or {}
                customer = Customer(customer_id=about["sub"], label=names.get("name") or names.get("full_name") or "회원", gender="", age="", job="", **(rows[0] if rows else {}))
                return Person(customer, SupabaseTalks(self.base, access))
        request.state.keys = None
        return None

    def set_risk(self, request: Request, risk_type: RiskType) -> None:
        access = self._access(request)
        try:
            self.base.insert(access, "profiles", {"user_id": claims(access)["sub"], "risk_type": risk_type, "diagnosed_on": today().isoformat()}, replace=True)
        except Conflict:   # 다른 기기에서 탈퇴했다. 토큰은 끝날 때까지 통하지만 회원은 없다
            request.state.keys = None   # 지우지 않으면 로그인 화면으로 가도 다시 들어온 것으로 보여 같은 자리를 돈다
            raise SignedOut from None

    def sign_out(self, request: Request, response: Response) -> None:
        with suppress(SignedOut, Unreachable):   # 알리지 못해도 이 브라우저에서는 나간다
            access = self._access(request)
            if access:
                self.base.sign_out(access)
        request.state.keys = None

    def count_use(self, request: Request) -> bool:
        """오늘 쓴 횟수를 하나 늘린다. 다 썼으면 False. 회원이 고칠 수 없게 데이터베이스가 센다(supabase/schema.sql)."""
        return self.base.call(self._access(request), "count_use")

    def erase(self, request: Request) -> None:
        self.base.call(self._access(request), "delete_me")
        request.state.keys = None

    def hand_over(self, request: Request, response: Response) -> None:
        """이 요청에서 새로 받은 열쇠를 브라우저에 주거나, 쓸 수 없게 된 열쇠를 지운다."""
        if not hasattr(request.state, "keys"):
            return
        keys: Tokens | None = request.state.keys
        for name, value in ((ACCESS, keys and keys.access), (REFRESH, keys and keys.refresh)):
            if value:
                response.set_cookie(name, value, max_age=MONTH, httponly=True, samesite="lax", secure=self.secure)
            else:
                response.delete_cookie(name)

    def _access(self, request: Request, renew: bool = False) -> str | None:
        keys: Tokens | None = getattr(request.state, "keys", None)
        if keys and not renew:
            return keys.access
        access, refresh = request.cookies.get(ACCESS, ""), keys.refresh if keys else request.cookies.get(REFRESH)
        if not refresh:
            return None
        ends = claims(access).get("exp")
        if not renew and isinstance(ends, int) and ends - time.time() > MARGIN:
            return access
        try:
            request.state.keys = self.base.refresh(refresh)
        except SignedOut:
            request.state.keys = None
            return None
        return request.state.keys.access


Door = PasswordDoor | GoogleDoor


def open_door() -> Door:
    """설정을 보고 문을 고른다. 반만 적었거나 관리자 열쇠를 적었으면 켜지 않는다."""
    names = ("SUPABASE_URL", "SUPABASE_PUBLISHABLE_KEY", "GOOGLE_CLIENT_ID")
    url, key, client_id = (os.environ.get(name) for name in names)
    if not (url or key or client_id):
        return PasswordDoor()
    if not (url and key and client_id):
        missing = ", ".join(name for name, value in zip(names, (url, key, client_id)) if not value)
        raise SystemExit(f"{missing}가 비어 있어요. 세 값을 모두 적어 주세요.")
    if key.startswith("sb_secret_") or claims(key).get("role") == "service_role":
        raise SystemExit("SUPABASE_PUBLISHABLE_KEY에 관리자 열쇠가 들어 있어요. sb_publishable_로 시작하는 값으로 바꿔 주세요.")
    return GoogleDoor(Supabase(url, key), client_id, os.environ.get("SITE_URL") or f"http://localhost:{os.environ.get('UI_PORT', '7860')}")
