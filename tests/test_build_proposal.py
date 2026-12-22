"""기획서 변환: 마크다운이 인쇄용 HTML로 바뀌는 부분만 본다. PDF는 사람이 쪽마다 확인한다."""
from tools import build_proposal
from tools.build_proposal import to_html

COVER = "<!-- cover -->\n<p align=\"center\"><img src=\"assets/logo.svg\" width=\"96\" alt=\"로고\"></p>\n\n# 가상 문서\n<!-- /cover -->\n"
SVG = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"><text>그림 글자</text></svg>'


def convert(tmp_path, body, monkeypatch):
    monkeypatch.setattr(build_proposal, "FONT", tmp_path / "없는글꼴.woff2")
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets" / "logo.svg").write_text(SVG, encoding="utf-8")
    (tmp_path / "assets" / "그림.svg").write_text(SVG, encoding="utf-8")
    source = tmp_path / "문서.md"
    source.write_text(COVER + body, encoding="utf-8")
    page, title = to_html(source)
    return page.split("<body>")[1], title


FIGURE = "\n## 1. 장\n\n**그림 1.** 제목이다\n\n![그림 1](assets/그림.svg)\n\n<sub>자료: 가상</sub>\n"


def test_a_figure_is_inlined_with_its_title_and_source(tmp_path, monkeypatch):
    read = []
    original = build_proposal.inline_svg
    monkeypatch.setattr(build_proposal, "inline_svg", lambda path: read.append(str(path)) or original(path))
    body, title = convert(tmp_path, FIGURE, monkeypatch)
    assert title == "가상 문서"
    # 문서가 어느 드라이브에 있든 그림 경로에 주소(file:)가 섞이면 안 된다
    assert read == [str((tmp_path / "assets" / "그림.svg").resolve())]
    figure = body[body.index("<figure>"):body.index("</figure>")]
    assert figure.index("제목이다") < figure.index("<svg") < figure.index("자료: 가상")
    assert "<sub>" not in body


def test_the_cover_image_points_to_a_file(tmp_path, monkeypatch):
    body, _ = convert(tmp_path, FIGURE, monkeypatch)
    assert f'src="{(tmp_path / "assets" / "logo.svg").resolve().as_uri()}"' in body


def test_boxes_in_a_row_stay_apart_and_keep_their_kind(tmp_path, monkeypatch):
    body, _ = convert(tmp_path, "\n> **한계** 하나\n\n> **참고** 둘\n", monkeypatch)
    assert body.count("<blockquote") == 2
    assert body.index('class="limit"') < body.index('class="note"')


def test_a_pagebreak_right_after_the_cover_adds_no_blank_page(tmp_path, monkeypatch):
    # 표지는 스스로 쪽을 넘긴다. 바로 뒤의 쪽 나눔까지 살리면 빈 쪽이 생긴다
    body, _ = convert(tmp_path, "\n<!-- pagebreak -->\n\n## 요약\n\n한 줄\n\n<!-- pagebreak -->\n\n## 1. 장\n", monkeypatch)
    assert body.count('class="pagebreak"') == 1
    assert body.index("요약") < body.index('class="pagebreak"')
