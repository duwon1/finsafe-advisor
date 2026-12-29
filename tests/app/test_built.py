"""빌드한 화면(app/static)이 소스(web/)와 짝인지. 만든 결과를 저장소에 넣으므로, 소스만 고치고 빌드를 잊으면 옛 화면이 나간다."""
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
STAMP = json.loads((ROOT / "web/stamp.json").read_text(encoding="utf-8"))
CLOCK = {"clock": "4859943ff30a367e", "loop": "bb31c97b0d1ebf4c", "machine": "7ba86f8cf2c15fad", "poses": "d67d4f571e7a9799", "rings": "ab4c92f1b7ba4306",
         "shaders": "2286755fdac8de27", "stage": "0451e15d7c9f909b"}


def mark(path: Path) -> str:
    raw = path.read_bytes()
    return hashlib.sha256(raw if path.suffix == ".woff2" else raw.replace(b"\r", b"")).hexdigest()[:16]   # 줄바꿈은 컴퓨터마다 다르다


def test_the_screens_are_built_from_these_sources():
    sources = [f for top in ("web/src", "web/public") for f in (ROOT / top).rglob("*") if f.is_file()] + [ROOT / "web/build.mjs", ROOT / "web/package-lock.json"]
    built = [f for f in (ROOT / "app/static").rglob("*") if f.is_file()]
    for kind, files in (("sources", sources), ("built", built)):
        assert {f.relative_to(ROOT).as_posix(): mark(f) for f in files} == STAMP[kind], "web 폴더에서 npm run build를 돌려 주세요"


def test_the_clock_is_as_it_was():
    """작성자가 확정한 시계다. 다른 일을 하다가 바뀌면 안 된다. 일부러 고쳤으면 이 표도 고친다."""
    assert {name: mark(ROOT / f"web/src/clock/{name}.js") for name in CLOCK} == CLOCK


def test_the_phone_layout_reaches_older_phones():
    """빌드 도구가 줄여 쓴 (width<=820px)는 2023년 전의 사파리가 모른다. 모르면 휴대폰에서 PC 배치가 나온다."""
    styles = "".join(file.read_text(encoding="utf-8") for file in (ROOT / "app/static/assets").glob("*.css"))
    assert "max-width:820px" in styles and "max-aspect-ratio:1/1" in styles.replace(" ", "") and not re.search(r"@media[^{]*[<>]=", styles)


def test_words_from_the_server_are_only_put_in_as_text():
    for file in (ROOT / "web/src").rglob("*.js*"):
        assert not re.search("dangerouslySetInnerHTML|innerHTML|insertAdjacentHTML", file.read_text(encoding="utf-8")), file.name


@pytest.mark.parametrize("name, live", [("index", False), ("signin", False), ("arrive", False), ("privacy", False), ("notice", False), ("login", True), ("profile", True), ("survey", True), ("chat", True), ("funds", True)])
def test_react_is_only_sent_to_the_screens_that_change(name, live):
    """글이 고정된 화면은 HTML로만 나간다. 첫 화면이 React를 기다리지 않는다."""
    todo, seen = re.findall(r"/static/assets/([\w.-]+\.js)", (ROOT / f"app/static/{name}.html").read_text(encoding="utf-8")), set()
    while todo:
        file = todo.pop()
        if file not in seen:
            seen.add(file)
            todo += re.findall(r"""["'`]\./([\w.-]+\.js)["'`]""", (ROOT / "app/static/assets" / file).read_text(encoding="utf-8"))
    assert any(file.startswith("react-") for file in seen) == live


@pytest.mark.parametrize("name", ["index", "signin", "login", "profile", "survey", "privacy", "notice"])
def test_the_clock_is_started_by_one_script_on_every_screen_that_shows_it(name):
    """화면을 옮길 때 시계를 새로 만들지 않으려면, 시계가 있는 화면은 모두 같은 스크립트(entries/move.js)가 켜야 한다. 화면마다 다른 것은 data-start에 적힌 스크립트뿐이다."""
    page = (ROOT / f"app/static/{name}.html").read_text(encoding="utf-8")
    assert re.search(r'<div class="stage[^"]*" id="stage"></div>', page)
    [script] = re.findall(r"<script[^>]*>", page)
    assert re.fullmatch(r'<script type="module" src="/static/assets/move-[\w-]+\.js">', script)
    own = re.search(r'<div id="root"(?: data-start="/static/assets/([\w-]+)\.js")?>', page)
    assert own and (own[1] or "").partition("-")[0] == {"index": "main", "privacy": "", "notice": ""}.get(name, name)


def test_screens_change_places_only_through_go():
    """location.href로 옮기면 문서가 새로 열려 시계가 처음부터 다시 켜진다. 상담 화면은 문서를 새로 연다."""
    for file in (ROOT / "web/src").rglob("*.js*"):
        if file.name not in ("go.js", "move.js", "Chat.jsx", "arrive.js"):
            assert not re.search(r"location\.(href *=|assign|replace)", file.read_text(encoding="utf-8")), file.name


@pytest.mark.skipif(not shutil.which("node"), reason="Node가 있을 때만 실행")
def test_the_rules_of_the_screens():
    """web/tests. 상담의 상태, 설문의 차례, 서버 부르기."""
    done = subprocess.run(["node", "--test", "--test-reporter=tap", *map(str, sorted((ROOT / "web/tests").glob("*.test.js")))], capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert done.returncode == 0 and int(re.search(r"^# pass (\d+)", done.stdout, re.M)[1]) > 0, done.stdout[-3000:]   # 하나도 돌지 않아도 0으로 끝난다
