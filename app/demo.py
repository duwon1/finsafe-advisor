"""발표할 때만 노트북에서 켜는 시연 서버: python -m app.demo

배포한 사이트의 "시연" 단추를 누른 사람은 로그인하지 않고 이 서버의 상담으로 들어온다. 사이트(app/relay.py) → 문지기(app/gate.py) → 여기로 이어진다.
AI Hub의 상품 8,000개는 나라 밖으로 내보내면 안 되므로, 파일은 이 노트북에만 있고 사이트는 화면만 전해 준다. 발표가 끝나면 끈다.
"""
import os
import secrets
from uuid import uuid4

from fastapi import FastAPI, Request, Response
from fastapi.responses import RedirectResponse

from app.desk import CHAT
from app.door import PasswordDoor, today
from app.settings import load_env
from app.web import create_app
from core.models import Customer

PORT = 7951


class DemoDoor(PasswordDoor):
    """누르면 바로 들어오는 문. 누구나 누를 수 있어서 작성자의 진짜 계정이 아니라 시연용 고객으로 들어온다. 상담은 브라우저마다 따로 보인다."""
    kind, secure = "demo", True

    def enter(self, request: Request, response: Response) -> None:
        self.open(Customer(customer_id="DEMO", label=os.environ.get("DEMO_NAME") or "시연 고객", gender="", age="", job="", risk_type="안정추구형", diagnosed_on=today()), request, response)

    def sign_in(self, *_) -> bool:
        return False   # 연습 계정의 비밀번호는 저장소에 적혀 있다


def create_demo(**settings) -> FastAPI:
    door = DemoDoor()
    app = create_app(door=door, practice=False, **settings)

    @app.get("/demo")
    def enter(request: Request) -> RedirectResponse:
        response = RedirectResponse("/chat", 303)
        door.enter(request, response)
        response.set_cookie(CHAT, str(uuid4()), httponly=True, samesite="lax", secure=True)   # 늘 새 상담으로 연다
        return response

    return app


def main() -> None:
    import uvicorn
    load_env()
    if not os.environ.get("DECISION_LOG_DIR"):
        raise SystemExit("DECISION_LOG_DIR를 저장소 밖의 폴더로 적어 주세요. 상담 기록에 실제 상품의 이름이 남아요.")
    uvicorn.run(create_demo(), host="127.0.0.1", port=int(os.environ.get("DEMO_PORT") or PORT), log_level="warning")


if __name__ == "__main__":
    main()
