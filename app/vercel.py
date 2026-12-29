"""버셀이 켜는 서버. 내 컴퓨터에서는 python -m app.web으로 켠다.

버셀은 이 파일을 불러와 app을 찾는다. 로그인 설정이 없으면 켜지지 않는다. 그때의 로그인은 비밀번호가 저장소에 적힌 연습 계정이라 인터넷에 열리면 안 된다.
"""
import os

from agents.web import Keenable
from app.door import open_door
from app.web import create_app

os.environ.setdefault("SITE_URL", f"https://{os.environ['VERCEL_PROJECT_PRODUCTION_URL']}")   # 버셀이 알려 주는 이 사이트의 주소
door = open_door()
if door.kind != "google":
    raise SystemExit("SUPABASE_URL, SUPABASE_PUBLISHABLE_KEY, GOOGLE_CLIENT_ID가 없어요. 버셀의 Environment Variables에 적어 주세요.")
app = create_app(door=door, practice=False, search=Keenable(os.environ.get("KEENABLE_API_KEY")))
