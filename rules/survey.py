"""투자성향 검사. 정해진 11문항의 점수를 코드가 더해 다섯 성향 가운데 하나로 정한다. AI는 쓰지 않는다.

점수, 구간, 안정형으로 굳히는 답, 10% 상한은 하나은행 「금융투자상품 투자권유기준」을 따르고(2026-12-24 원문 확인) 묻는 말만 쉽게 바꿨다.
설계와 출처: docs/specs/2026-12-24-risk-survey-design.md
"""
from typing import NamedTuple

from core.models import RiskType


class Option(NamedTuple):
    text: str
    score: float


class Question(NamedTuple):
    key: str
    text: str
    options: list[Option]
    help: str = ""
    many: bool = False   # 여러 개를 고를 수 있다


class SurveyResult(NamedTuple):
    risk_type: RiskType
    why: str | None = None   # 점수와 다르게 정했을 때의 까닭


class SurveyError(ValueError):
    """빠지거나 없는 보기를 고른 답."""


def _q(key: str, text: str, *options: tuple[str, float], help: str = "", many: bool = False) -> Question:
    return Question(key, text, [Option(*o) for o in options], help, many)


QUESTIONS = [
    _q("age", "나이가 어떻게 되세요?", ("19세 이하", 2.5), ("20대", 2.5), ("30대", 2.0), ("40대", 1.5), ("50대", 1.0), ("60대 이상", 0.5)),
    _q("assets", "전체 재산에서 금융자산은 얼마나 되나요?", ("10% 이하", 0.5), ("10~20%", 0.5), ("20~30%", 1.0), ("30~50%", 1.0), ("50% 초과", 1.5),
       help="예금, 적금, 주식, 펀드처럼 금융회사에 있는 돈이에요. 집이나 땅은 빼고 계산해 주세요."),
    _q("share", "금융자산에서 투자상품은 얼마나 되나요?", ("5% 이하", 0.5), ("5~10%", 0.5), ("10~15%", 1.0), ("15~20%", 1.5), ("20% 초과", 2.0),
       help="주식, 펀드, 채권처럼 원금을 잃을 수 있는 상품이에요."),
    _q("income", "1년 소득은 얼마인가요?", ("3천만 원 이하", 0.5), ("3천만~5천만 원", 1.0), ("5천만~7천만 원", 1.0), ("7천만~9천만 원", 1.5), ("9천만 원 초과", 2.0)),
    _q("future", "앞으로 수입은 어떨 것 같으세요?", ("지금과 비슷하거나 늘 것 같아요", 3.5), ("줄거나 불안정할 것 같아요", 1.5), ("일정한 수입이 없거나 연금을 받아요", 0.5)),
    _q("tried", "가입해 본 상품을 모두 골라 주세요", ("예금, 적금, 국채, MMF", 1.0), ("채권형 펀드", 2.5), ("혼합형 펀드", 3.5), ("인덱스 주식형 펀드", 4.5), ("주식형 펀드, 주식, 파생상품", 5.5),
       help="여러 개를 골라도 돼요.", many=True),
    _q("knows", "금융상품을 얼마나 알고 계세요?", ("예금과 적금만 알아요", 1.0), ("주식, 채권, 펀드의 차이를 알아요", 2.5), ("주식, 채권, 펀드의 구조와 위험까지 잘 알아요", 4.0), ("파생상품까지 잘 알아요", 5.5)),
    _q("purpose", "이번에 넣을 돈은 어떤 돈인가요?", ("결혼이나 교육에 쓸 돈", 1.0), ("곧 써야 할 전세금이나 보증금", 2.0), ("노후 자금", 3.0), ("여유 자금", 4.0)),
    _q("principal", "원금과 수익 중 어느 쪽이 더 중요하세요?", ("원금은 꼭 지켜야 해요", 1.0), ("원금도 중요하지만 수익도 바라요", 2.0), ("손해를 보더라도 수익이 중요해요", 3.0)),
    _q("loss", "손해를 어디까지 견딜 수 있으세요?", ("조금도 안 돼요", 1.0), ("10%까지", 2.0), ("20%까지", 4.0), ("50%까지", 6.0), ("70%까지", 8.5), ("전부 잃어도 괜찮아요", 10.0),
       help="1천만 원을 넣었다면 10%는 100만 원이에요."),
    _q("period", "이 돈을 언제까지 넣어 둘 수 있으세요?", ("6개월 미만", 0.5), ("6개월~1년", 1.0), ("1~2년", 1.5), ("2~3년", 2.0), ("3년 이상", 2.5)),
]

FULL = sum(max(o.score for o in q.options) for q in QUESTIONS)   # 42
SCALE: list[tuple[float, RiskType]] = [(47, "안정형"), (59, "안정추구형"), (73, "위험중립형"), (87, "적극투자형")]   # 100점으로 바꾼 점수가 이보다 작으면
MUST_KEEP = {("purpose", 1): "곧 써야 할 전세금이나 보증금이라고 하셔서", ("principal", 0): "원금을 꼭 지켜야 한다고 하셔서", ("loss", 0): "원금을 조금도 잃으면 안 된다고 하셔서"}
TEN_PERCENT = ("loss", 1)

ABOUT: dict[RiskType, str] = {
    "안정형": "원금을 잃고 싶지 않아요. 예금 이자 정도면 돼요.",
    "안정추구형": "손해는 되도록 피하면서 예금보다 조금 더 벌고 싶어요.",
    "위험중립형": "예금보다 더 벌 수 있다면 어느 정도의 손해는 괜찮아요.",
    "적극투자형": "손해를 볼 수 있어도 높은 수익을 바라요.",
    "공격투자형": "크게 잃을 수 있어도 훨씬 높은 수익을 바라요.",
}


def risk_type_for(points: float) -> RiskType:
    return next((risk_type for limit, risk_type in SCALE if points / FULL * 100 < limit), "공격투자형")


def judge(answers: list[list[int]]) -> SurveyResult:
    """answers는 문항 차례대로, 고른 보기의 번호(0부터)들이다."""
    if len(answers) != len(QUESTIONS):
        raise SurveyError("답의 수가 맞지 않음")
    for question, chosen in zip(QUESTIONS, answers):
        if not chosen or len(set(chosen)) != len(chosen) or (len(chosen) > 1 and not question.many) or not all(0 <= n < len(question.options) for n in chosen):
            raise SurveyError(f"답할 수 없는 보기: {question.key}")
    picked = {(q.key, n) for q, chosen in zip(QUESTIONS, answers) for n in chosen}
    for answer, reason in MUST_KEEP.items():
        if answer in picked:
            return SurveyResult("안정형", f"{reason} 점수와 상관없이 안정형으로 정했어요.")
    # 여러 개를 고르는 문항은 가장 높은 점수 하나만 센다. 만점이 42점이 되려면 그래야 한다
    result = risk_type_for(sum(max(q.options[n].score for n in chosen) for q, chosen in zip(QUESTIONS, answers)))
    if TEN_PERCENT in picked and result in ("적극투자형", "공격투자형"):
        return SurveyResult("위험중립형", "손해는 10%까지만 견딜 수 있다고 하셔서 위험중립형보다 높게 정하지 않았어요.")
    return SurveyResult(result)
