"""PDF에서 뽑은 상품 설명은 문장 중간에서, 때로는 낱말 중간에서 줄이 바뀐다. 고객이 읽을 문장으로 되돌린다.

모델이 읽는 설명은 바꾸지 않는다. 학습과 채점에 쓴 글 그대로여야 점수를 견줄 수 있다.
"""
import re
from collections import Counter
from collections.abc import Iterable

_POINT_RE = re.compile(r"(?:[!?]|\.(?!(?<=\d\.)\s*\n\s*\d))(?=\s|$)")   # 0.22%의 점은 문장 끝이 아니다. 줄이 바뀌어 "0."과 "22%"로 갈라져도 그렇다
_ITEM_RE = re.compile(r"\s*(?:[-•·○●■□▶※*①-⑳<\[]|\(?\d{1,2}[.)](?!\d)|[가나라마바사아자차카타파하][.)]|$)")   # 목록이나 제목의 시작, 또는 빈 줄
_DONE_RE = re.compile(r"[가-힣](?<![보마])다\s*$")   # 점 없이 끝난 문장. "보다", "마다"와 낱말의 첫 글자 "다"는 끝이 아니다
_ON_RE = re.compile(r"\s*(?:는|고|면|며|만|라고|라는|는데)(?=[\s,.])")   # "보장된다 / 는 뜻은 아닙니다"처럼 앞말에 붙는 말
_SHORT = 0.2   # 가장 긴 줄의 이만큼도 안 되는 줄은 제목이다. 실제 설명 8,000개에서 더 낮춰도 완전한 문장이 늘지 않는 값이다


def _breaks(text: str) -> list[int]:
    """문장이 끝나는 자리."""
    ends = [m.end() for m in _POINT_RE.finditer(text)]
    lines, start = text.split("\n"), 0
    width = max(len(line.strip()) for line in lines)
    for line, after in zip(lines, lines[1:]):
        start += len(line) + 1
        if _ITEM_RE.match(after) or (_DONE_RE.search(line) and not _ON_RE.match(after)) or len(line.strip()) < width * _SHORT:
            ends.append(start)
    return sorted({*ends, len(text)})


def sentence_at(text: str, start: int, end: int) -> str:
    """start부터 end까지가 든 문장."""
    breaks = _breaks(text)
    begin = max((b for b in breaks if b <= start), default=0)
    return text[begin:next(b for b in breaks if b >= end)].strip()


def split_sentences(text: str) -> list[str]:
    starts = [0, *_breaks(text)]
    return [s for a, b in zip(starts, starts[1:]) if (s := text[a:b].strip())]


def _bare(word: str) -> str:
    return word.strip(".,()[]'\"“”‘’·:;")


class Joiner:
    """줄 끝과 다음 줄 처음이 한 낱말인지, 다른 설명에서 붙여 쓴 적과 띄어 쓴 적을 세어 정한다."""

    def __init__(self, texts: Iterable[str]):
        self._words: Counter[str] = Counter()
        self._pairs: Counter[tuple[str, str]] = Counter()
        for text in texts:
            for line in text.split("\n"):
                words = [_bare(w) for w in line.split()]
                self._words.update(words[1:-1])   # 줄의 처음과 끝 낱말은 잘린 것일 수 있다
                self._pairs.update(zip(words[1:-1], words[2:-1]))

    def join(self, text: str) -> str:
        joined = text.split("\n")[0].rstrip()
        for line in text.split("\n")[1:]:
            line = line.strip()
            last, first = (joined.split() or [""])[-1], (line.split() or [""])[0]
            apart = self._pairs[_bare(last), _bare(first)]
            cut = re.search(r"\d\.$", last) and first[:1].isdigit() or _ON_RE.match(first + " ") or first == "다."
            joined += line if cut or self._words[_bare(last + first)] > apart else " " + line
        return joined
