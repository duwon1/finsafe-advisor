"""회원의 주소: 로그인, 투자성향, 설문, 탈퇴. 들어오는 방법은 app/door.py에 있다."""
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field

from app.accounts import demo_accounts
from app.desk import CHAT, Desk
from app.door import NONCE, Person, today
from core.models import RiskType
from rules.diagnosis import diagnosis_state
from rules.suitability import allowed_range
from rules.survey import ABOUT, QUESTIONS, SurveyError, judge

WRONG = "아이디 또는 비밀번호가 올바르지 않습니다."
CHANGED = "바뀐 내용으로 투자성향을 다시 확인해 주세요."
NO_DIAGNOSIS = {"없음": "투자성향을 먼저 선택해 주세요. 맞는 상품을 추천하는 데 필요합니다.",
                "기한 지남": "투자성향을 확인한 지 1년이 지났습니다. 다시 확인해 주세요."}


class Login(BaseModel):
    login_id: str = Field(max_length=100)
    password: str = Field(max_length=200)


class Arrived(BaseModel):
    id_token: str = Field(default="", max_length=8000)
    error: str = Field(default="", max_length=200)


class Profile(BaseModel):
    unchanged: bool


class Risk(BaseModel):
    risk_type: RiskType


class Survey(BaseModel):
    answers: list[list[int]]   # 문항 차례대로, 고른 보기의 번호들


def about(person: Person, member: bool) -> dict:
    """화면에 보여 줄 회원. member: 탈퇴할 수 있는지. 여럿이 함께 쓰는 계정은 지울 수 없다."""
    c = person.customer
    state = diagnosis_state(c, today())
    return {"label": c.label, "about": f"{c.age} {c.job}".strip(), "risk_type": c.risk_type, "diagnosed_on": c.diagnosed_on, "state": state,
            "grades": allowed_range(c.risk_type) if c.risk_type else None, "guide": NO_DIAGNOSIS.get(state), "member": member}


def routes(desk: Desk) -> APIRouter:
    router, door = APIRouter(), desk.door
    Signed = Annotated[Person, Depends(desk.signed)]

    # ---- 들어오고 나가기 ----

    if door.kind == "google":
        @router.get("/auth/google")
        def google(request: Request) -> Response:
            return door.start(request)

        @router.post("/auth/callback")
        def callback(body: Arrived, request: Request, response: Response) -> dict:
            arrived = door.arrive(request, body.id_token, body.error)
            response.delete_cookie(NONCE, path="/auth")
            if arrived:
                response.delete_cookie(CHAT)
            return {"to": "/profile" if arrived else "/login?again"}

        @router.post("/api/leave")
        def leave(request: Request, response: Response, person: Signed) -> dict:
            """탈퇴. 로그인 기록과 투자성향, 상담을 모두 지운다."""
            door.erase(request)
            response.delete_cookie(CHAT)
            return {"ok": True}
    else:
        @router.get("/api/demo")
        def demo() -> list[dict]:
            return demo_accounts()

        @router.post("/api/login")
        def login(body: Login, request: Request, response: Response) -> dict:
            if not door.sign_in(body.login_id, body.password, request, response):
                raise HTTPException(401, WRONG)
            response.delete_cookie(CHAT)
            return {"ok": True}

    @router.post("/api/logout")
    def logout(request: Request, response: Response) -> dict:
        door.sign_out(request, response)
        response.delete_cookie(CHAT)
        return {"ok": True}

    # ---- 투자성향 ----

    @router.get("/api/me")
    def me(person: Signed) -> dict:
        return about(person, door.kind == "google")

    @router.post("/api/profile")
    def profile(body: Profile, request: Request, response: Response, person: Signed) -> dict:
        state = diagnosis_state(person.customer, today())
        if state != "있음" or not body.unchanged:
            response.delete_cookie(CHAT)
            return {"ok": False, "text": NO_DIAGNOSIS.get(state, CHANGED)}
        if desk.current(request, person) is None:
            desk.open_talk(response)
        return {"ok": True}

    @router.post("/api/risk")
    def risk(body: Risk, request: Request, response: Response, person: Signed) -> dict:
        """회원이 고른 투자성향을 오늘 정한 것으로 적고 새 상담을 연다."""
        door.set_risk(request, body.risk_type)
        desk.open_talk(response)
        return {"ok": True}

    @router.get("/api/survey")
    def survey(person: Signed) -> list[dict]:
        return [{"text": q.text, "help": q.help, "many": q.many, "options": [o.text for o in q.options]} for q in QUESTIONS]

    @router.post("/api/survey")
    def survey_result(body: Survey, person: Signed) -> dict:
        """결과만 알려 준다. 나이와 소득이 든 답은 어디에도 적지 않고, 회원이 시작하기를 누르면 /api/risk가 성향만 적는다."""
        try:
            result = judge(body.answers)
        except SurveyError as error:
            raise HTTPException(422, str(error)) from None
        return {"risk_type": result.risk_type, "why": result.why, "about": ABOUT[result.risk_type], "grades": allowed_range(result.risk_type)}

    return router
