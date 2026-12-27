"""구글에서 돌아온 화면(app/static/arrive.html)의 코드를 Node에서 돌린다. 로그인할 때 꼭 지나는 곳이라 글자만 보지 않고 실제로 돌려 본다."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

PAGE = (Path(__file__).parents[2] / "app/static/arrive.html").read_text(encoding="utf-8")
AROUND = """
const did = [];
globalThis.location = { hash: HASH, pathname: '/auth/callback', replace: to => did.push(['옮김', to]) };
globalThis.history = { replaceState: (a, b, to) => did.push(['주소를 지움', to]) };
globalThis.fetch = async (url, o) => { did.push(['보냄', url, o.method, JSON.parse(o.body)]); if (REPLY === null) throw new TypeError('끊김'); return { json: async () => JSON.parse(REPLY) }; };
"""


@pytest.mark.skipif(not shutil.which("node"), reason="Node가 있을 때만 실행")
@pytest.mark.parametrize("after, reply, sent, goes", [
    ("#id_token=a.b-_.c&authuser=0&prompt=none", '{"to": "/profile"}', {"id_token": "a.b-_.c", "error": ""}, "/profile"),
    ("#error=access_denied", '{"to": "/login?again"}', {"id_token": "", "error": "access_denied"}, "/login?again"),
    ("", None, {"id_token": "", "error": ""}, "/login?again"),       # 서버에 닿지 않음
    ("#id_token=x", "서버 오류", {"id_token": "x", "error": ""}, "/login?again"),
    ("#id_token=x&to=https://evil.example", "{}", {"id_token": "x", "error": ""}, "/login?again"),
])
def test_the_page_hands_the_token_over_and_moves_on(tmp_path, after, reply, sent, goes):
    script = re.search(r"<script type=\"module\">(.*?)</script>", PAGE, re.S)[1]
    file = tmp_path / "arrive.mjs"
    file.write_text(AROUND.replace("HASH", json.dumps(after)).replace("REPLY", json.dumps(reply)) + script + "\nconsole.log(JSON.stringify(did));", encoding="utf-8")
    done = subprocess.run(["node", str(file)], capture_output=True, text=True, encoding="utf-8", timeout=20)
    assert json.loads(done.stdout) == [["주소를 지움", "/auth/callback"], ["보냄", "/auth/callback", "POST", sent], ["옮김", goes]], done.stderr


def test_a_member_who_waits_too_long_can_start_again():
    assert 'href="/login"' in PAGE and "<noscript>" in PAGE
