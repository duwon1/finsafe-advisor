"""기획서 마크다운을 인쇄용 HTML과 A4 PDF로 만든다.

    python tools/build_proposal.py docs/proposal.md 결과.pdf [--html 결과.html]

- 마크다운은 GitHub에서도 그대로 보이게 쓴다. 이 스크립트는 아래 약속만 PDF용으로 바꾼다.
    <!-- cover --> ... <!-- /cover -->    표지 한 쪽
    <!-- pagebreak -->                    쪽 나눔
    **그림 N.** 제목 / ![..](x.svg) / <sub>자료</sub>    번호·제목이 위, 자료가 아래인 그림
    **표 N.** 제목 (표 바로 위)           표 제목
    > **참고** / **사례** / **한계**      상자
- SVG는 HTML 안에 그대로 넣는다. <img>로 넣으면 문서 글꼴이 그림 속 글자에 닿지 않는다.
- 필요한 것: python-markdown, Chrome(또는 Edge). PDF 제목은 문서의 첫 # 제목이다.
"""
import argparse
import base64
import html
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import markdown

REPO = Path(__file__).resolve().parent.parent
FONT = REPO / "docs" / "assets" / "fonts" / "PretendardVariable.woff2"
BROWSERS = (
    "chrome", "google-chrome", "chromium", "msedge",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
)

CSS = """
@page { size: A4; margin: 20mm 18mm 20mm;
  @top-right { content: "__TITLE__"; font: 8pt "Pretendard Variable", "Malgun Gothic", sans-serif; color: #5b6470; }
  @bottom-center { content: counter(page) " / " counter(pages); font: 8pt "Pretendard Variable", "Malgun Gothic", sans-serif; color: #5b6470; } }
@page cover { margin: 0; @top-right { content: none; } @bottom-center { content: none; } }
__FONT_FACE__
* { box-sizing: border-box; }
html { font-family: "Pretendard Variable", "Pretendard", "Malgun Gothic", "Apple SD Gothic Neo", sans-serif; }
body { margin: 0; font-size: 10pt; line-height: 1.62; color: #16181d; word-break: keep-all; overflow-wrap: break-word; }
.cover { page: cover; height: 297mm; padding: 62mm 24mm 0; break-after: page; border-top: 9mm solid #3a2cc0; }
.cover img { width: 30mm; height: auto; }
.cover p { text-align: left !important; margin: 0; }
.cover h1 { font-size: 34pt; line-height: 1.15; margin: 14mm 0 5mm; color: #16181d; border: 0; padding: 0; letter-spacing: -0.5pt; }
.cover p strong { font-size: 15pt; font-weight: 600; color: #3a2cc0; }
.cover p:last-child { margin-top: 92mm; font-size: 10.5pt; color: #5b6470; border-top: .6pt solid #d5d9e0; padding-top: 5mm; }
.pagebreak { break-after: page; height: 0; }
h1 { font-size: 20pt; margin: 0 0 6pt; }
h2 { font-size: 14.5pt; line-height: 1.3; margin: 20pt 0 8pt; padding-bottom: 4pt; color: #16181d; border-bottom: 1.6pt solid #3a2cc0; break-after: avoid; }
.pagebreak + h2, .pagebreak + .summary > h2, .cover + .summary > h2 { margin-top: 0; }
h3 { font-size: 11.5pt; margin: 13pt 0 5pt; color: #3a2cc0; break-after: avoid; }
h4 { font-size: 10pt; margin: 10pt 0 4pt; break-after: avoid; }
p { margin: 0 0 6pt; }
ul, ol { margin: 0 0 6pt; padding-left: 15pt; }
li { margin: 1.5pt 0; }
li > p { margin: 0; }
strong { font-weight: 650; }
a { color: #3a2cc0; text-decoration: none; overflow-wrap: anywhere; }
table { border-collapse: collapse; width: 100%; margin: 3pt 0 10pt; font-size: 9pt; line-height: 1.45; font-feature-settings: "tnum"; }
thead { display: table-header-group; }
th { text-align: left; font-weight: 650; color: #16181d; border-top: 1.2pt solid #16181d; border-bottom: .8pt solid #16181d; padding: 4pt 6pt; background: #f5f6f9; }
td { border-bottom: .5pt solid #d5d9e0; padding: 4pt 6pt; vertical-align: top; }
tr { break-inside: avoid; }
tbody tr:last-child td { border-bottom: .8pt solid #16181d; }
.caption { font-size: 9pt; font-weight: 500; margin: 10pt 0 3pt; break-after: avoid; }
.caption strong { color: #3a2cc0; font-weight: 700; margin-right: 3pt; }
figure { margin: 10pt 0 12pt; break-inside: avoid; }
figure .art { border: .5pt solid #d5d9e0; border-radius: 3pt; padding: 6pt; }
figure svg, figure img { display: block; width: 100%; height: auto; }
figure .source, p.source { font-size: 7.8pt; color: #5b6470; margin: 3pt 0 0; }
blockquote { margin: 7pt 0 9pt; padding: 6pt 10pt; background: #f5f6f9; border-left: 2.5pt solid #3a2cc0; break-inside: avoid; font-size: 9.4pt; }
blockquote p { margin: 0 0 3pt; } blockquote p:last-child { margin: 0; }
blockquote.limit { border-left-color: #b42318; background: #fdecea; }
blockquote.case { border-left-color: #0a8f7a; background: #e2f5f1; }
.summary ol { padding-left: 0; list-style: none; counter-reset: claim; }
.summary ol > li { counter-increment: claim; position: relative; padding: 0 0 0 20pt; margin: 0 0 7pt; }
.summary ol > li::before { content: counter(claim); position: absolute; left: 0; top: 1pt; width: 14pt; height: 14pt; border-radius: 7pt; background: #3a2cc0; color: #fff; font-size: 8.5pt; font-weight: 700; line-height: 14pt; text-align: center; }
.summary > p:first-of-type { font-size: 12pt; line-height: 1.5; font-weight: 600; padding: 9pt 12pt; background: #efedff; border-radius: 3pt; margin-bottom: 10pt; }
code { font-family: "D2Coding", Consolas, "Malgun Gothic", monospace; font-size: 8.6pt; background: #f5f6f9; padding: 0 2pt; border-radius: 2pt; }
pre { font-size: 8.4pt; line-height: 1.4; background: #f5f6f9; padding: 7pt 9pt; border-radius: 3pt; white-space: pre-wrap; break-inside: avoid; }
pre code { background: none; padding: 0; }
sub { vertical-align: baseline; font-size: inherit; }
"""

CAPTION = re.compile(r"<p><strong>(그림|표) (\d+)\.</strong>\s*(.*?)</p>", re.S)
IMAGE = re.compile(r'<p><img alt="[^"]*" src="([^"]+)"\s*/?></p>')
SOURCE = re.compile(r"<p><sub>(.*?)</sub></p>", re.S)
BOXES = {"한계": "limit", "사례": "case", "참고": "note"}


def inline_svg(path: Path) -> str:
    """SVG 파일의 <svg> 요소만 꺼낸다. 문서 글꼴이 그림 속 글자에도 쓰이게 하려는 것이다."""
    text = path.read_text(encoding="utf-8")
    start = text.find("<svg")
    if start < 0:
        raise SystemExit(f"SVG가 아니다: {path}")
    return text[start:]


def picture(src: str, base: Path) -> str:
    path = (base / src).resolve()
    if not path.exists():
        raise SystemExit(f"그림 파일이 없다: {src}")
    if path.suffix.lower() == ".svg":
        return inline_svg(path)
    return f'<img src="{path.as_uri()}" alt="">'


def figures(body: str, base: Path) -> str:
    """제목 문단, 그림 문단, 자료 문단을 <figure> 하나로 묶는다."""
    def one(match: re.Match) -> str:
        kind, number, title = match.group(1), match.group(2), match.group(3)
        rest = body[match.end():]
        image = IMAGE.match(rest.lstrip())
        if kind == "표" or not image:
            return f'<p class="caption"><strong>{kind} {number}.</strong>{title}</p>'
        return (f'<figure><p class="caption"><strong>그림 {number}.</strong>{title}</p>'
                f'<div class="art">{picture(image.group(1), base)}</div>FIGURE_SOURCE</figure>')

    body = CAPTION.sub(one, body)
    # 묶인 그림의 원래 그림 문단과 자료 문단을 figure 안으로 옮긴다
    body = re.sub(r"FIGURE_SOURCE</figure>\s*" + IMAGE.pattern + r"\s*" + SOURCE.pattern,
                  lambda m: f'<p class="source">{m.group(2)}</p></figure>', body, flags=re.S)
    body = re.sub(r"FIGURE_SOURCE</figure>\s*" + IMAGE.pattern, "</figure>", body)
    if "FIGURE_SOURCE" in body:
        raise SystemExit("그림 제목 뒤에 그림이 오지 않는 곳이 있다")
    body = SOURCE.sub(lambda m: f'<p class="source">{m.group(1)}</p>', body)
    return IMAGE.sub(lambda m: f'<figure><div class="art">{picture(m.group(1), base)}</div></figure>', body)


def boxes(body: str) -> str:
    """상자마다 종류를 붙인다. 마크다운은 잇달아 나온 인용 블록을 하나로 합치므로 머리말에서 다시 나눈다."""
    def split(match: re.Match) -> str:
        parts = re.split(r"(?=<p><strong>(?:한계|사례|참고)</strong>)", match.group(1).strip())
        out = []
        for part in filter(str.strip, parts):
            label = re.match(r"<p><strong>(한계|사례|참고)</strong>", part)
            kind = f' class="{BOXES[label.group(1)]}"' if label else ""
            out.append(f"<blockquote{kind}>\n{part.strip()}\n</blockquote>")
        return "\n".join(out)
    return re.sub(r"<blockquote>(.*?)</blockquote>", split, body, flags=re.S)


def to_html(source: Path) -> tuple[str, str]:
    text = source.read_text(encoding="utf-8")
    base = source.parent
    found = re.search(r"^# (.+)$", text, re.M)
    if not found:
        raise SystemExit("첫 # 제목이 없다")
    title = found.group(1).strip()
    text = re.sub(r"(<!-- /cover -->\s*)<!-- pagebreak -->", r"\1", text)   # 표지는 스스로 쪽을 넘긴다
    text = re.sub(r"<!-- cover -->(.*?)<!-- /cover -->", r'<div class="cover" markdown="1">\1</div>', text, flags=re.S)
    text = text.replace("<!-- pagebreak -->", '<div class="pagebreak"></div>')
    # 요약 장은 다음 ## 앞까지를 한 덩어리로 묶어 따로 꾸민다
    text = re.sub(r"(^## 요약\n.*?)(?=^<div class=\"pagebreak\"|^## )", r'<div class="summary" markdown="1">\n\n\1\n</div>\n\n',
                  text, count=1, flags=re.S | re.M)
    body = markdown.markdown(text, extensions=["tables", "fenced_code", "md_in_html", "sane_lists"])
    body = boxes(figures(body, base))
    # 남은 그림(표지 로고)만 파일 주소로 바꾼다. 먼저 바꾸면 figures()가 주소를 경로로 읽어 그림을 못 찾는다
    body = re.sub(r'<img ([^>]*?)src="(assets/[^"]+)"', lambda m: f'<img {m.group(1)}src="{(base / m.group(2)).resolve().as_uri()}"', body)
    font = ""
    if FONT.exists():
        data = base64.b64encode(FONT.read_bytes()).decode("ascii")
        font = ('@font-face { font-family: "Pretendard Variable"; font-weight: 45 920; font-style: normal; '
                f'src: url(data:font/woff2;base64,{data}) format("woff2"); }}')
    css = CSS.replace("__TITLE__", title.replace('"', "'")).replace("__FONT_FACE__", font)
    page = (f'<!DOCTYPE html>\n<html lang="ko"><head><meta charset="utf-8"><title>{html.escape(title)}</title>\n'
            f"<style>{css}</style></head><body>\n{body}\n</body></html>\n")
    return page, title


def browser() -> str:
    for name in BROWSERS:
        found = shutil.which(name) or (name if Path(name).exists() else None)
        if found:
            return found
    raise SystemExit("Chrome이나 Edge를 찾지 못했다")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--html", type=Path, help="중간 HTML도 남긴다")
    args = parser.parse_args(argv)
    page, title = to_html(args.source.resolve())
    with tempfile.TemporaryDirectory() as folder:
        html_path = args.html.resolve() if args.html else Path(folder) / "proposal.html"
        html_path.write_text(page, encoding="utf-8")
        out = args.pdf.resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        done = subprocess.run([browser(), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                               f"--user-data-dir={Path(folder) / 'profile'}", "--virtual-time-budget=8000",
                               f"--print-to-pdf={out}", html_path.as_uri()], capture_output=True, text=True)
        if done.returncode != 0 or not out.exists():
            print(done.stderr[-800:], file=sys.stderr)
            return 1
    print(f"{out} ({out.stat().st_size // 1024} KB), 제목: {title}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
