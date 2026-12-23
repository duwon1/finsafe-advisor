"""상품 설명의 문장 끝만 존댓말로 바꾼다: "발생할 수 있다." → "발생할 수 있습니다."

고객이 읽는 주의 문장에 쓴다. AI가 다시 쓰면 뜻이 바뀔 수 있어 코드가 끝만 바꾼다. 근거로 대는 구절에는 쓰지 않는다.
"""
import re

_ENDING_RE = re.compile(r"(\S*[^\s니])다\.(?=\s|$)|(\S*아니)다\.(?=\s|$)")
# 받침 없는 말 뒤의 "다"는 "펀드다"처럼 이름 뒤에 붙은 것일 때가 많다. 아래는 그 자체로 형용사인 것이다
_ADJECTIVE_RE = re.compile("(?:아니|크|르|쁘|프|싸|느리|흐리|어리)$")
_N, _B = 4, 17   # 받침 ㄴ과 ㅂ의 번호


def _final(char: str) -> int:
    return (ord(char) - ord("가")) % 28 if "가" <= char <= "힣" else 0


def _polite(match: re.Match) -> str:
    stem = match[1] or match[2]
    last = stem[-1]
    if last == "는" and len(stem) > 1 and _final(stem[-2]):      # 않는다 → 않습니다
        return stem[:-1] + "습니다."
    if _final(last) == _N:                                        # 낸다 → 냅니다
        return stem[:-1] + chr(ord(last) + _B - _N) + "니다."
    if _final(last):                                              # 있다 → 있습니다
        return stem + "습니다."
    if _ADJECTIVE_RE.search(stem):                                # 아니다 → 아닙니다
        return stem[:-1] + chr(ord(last) + _B) + "니다."
    if last == "이" and not stem.endswith("차이"):                 # 원이다 → 원입니다
        return stem[:-1] + "입니다."
    return stem + "입니다."                                       # 펀드다, 1.48%다


def polite(text: str) -> str:
    return _ENDING_RE.sub(_polite, text)
