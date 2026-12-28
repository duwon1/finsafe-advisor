from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

RiskType = Literal["안정형", "안정추구형", "위험중립형", "적극투자형", "공격투자형"]
ProductType = Literal["퇴직연금", "주식형", "재간접", "채권형", "단기금융", "파생형"]
RiskPreference = Literal["높게", "낮게"]
Status = Literal["추천", "추가 질문", "진단 요청", "추천 없음", "오류"]
Verdict = Literal["맞음", "틀림", "정보에 없음"]
NeedAnswer = Literal["맞음", "안 맞음", "정보에 없음"]


class Product(BaseModel):
    product_id: str
    category: Literal["증권", "보험", "예금"]
    product_type: str
    product_name: str
    company: str
    risk_grade: int | None = Field(default=None, ge=1, le=6)
    risk_label: str | None = None
    principal_protected: bool = False
    total_fee_pct: float | None = None
    description: str
    details: dict[str, str] = {}   # 자료에 더 적힌 칸. 이름과 값을 그대로 담는다. 답하는 모델만 읽고, 고르는 모델과 검색은 읽지 않는다


class Term(BaseModel):
    """고객에게 쉽게 풀어 줄 낱말."""
    word: str
    meaning: str
    source: Literal["우체국 금융용어사전", "우체국 금융용어사전, 직접 고침", "직접 씀"]


class DemoQuestion(BaseModel):
    scenario: str
    question: str


class Customer(BaseModel):
    customer_id: str
    label: str
    gender: str
    age: str
    job: str
    risk_type: RiskType | None = None
    diagnosed_on: date | None = None   # 투자성향을 진단받은 날
    demo_questions: list[DemoQuestion] = []


class Conditions(BaseModel):
    purpose: str | None = None
    period_months: int | None = None
    amount_won: int | None = None
    product_type: ProductType | None = None
    risk_preference: RiskPreference | None = None


class Reason(BaseModel):
    text: str
    quote: str


class Recommendation(BaseModel):
    product_id: str
    reasons: list[Reason] = Field(min_length=1)


class Exclusion(BaseModel):
    product_id: str
    product_name: str
    reason: str
    basis: str


class RemovedSentence(BaseModel):
    product_id: str
    text: str
    reason: str


class DroppedRecommendation(BaseModel):
    product_id: str
    reason: str


class SelfCheck(BaseModel):
    """AI가 상품 정보를 다시 읽고 자기 문장 하나를 판단한 결과."""
    product_id: str
    before: str
    after: str | None                 # 고객에게 나간 글. 지웠으면 None
    verdict: Verdict | None           # 처음 문장에 대한 판단. 답을 읽지 못했으면 None
    why: str | None = None            # 그대로 나가지 못한 까닭
    quote: str | None = None          # after의 근거
    shown: Literal["그대로", "원문", "지움"]   # 원문: AI 문장 대신 상품 설명의 문장을 보여 줬다


class NeedCheck(BaseModel):
    """고객이 꼭 원한다고 말한 것 하나에 상품 하나가 맞는지."""
    product_id: str
    need: str
    answer: NeedAnswer
    quote: str | None = None


class ConsultResult(BaseModel):
    status: Status
    customer_id: str
    question: str
    conditions: Conditions | None = None
    exclusions: list[Exclusion] = []
    recommendations: list[Recommendation] = []
    picked: list[str] = []            # 이유 없이 번호로만 고른 상품(pick_only)
    removed_sentences: list[RemovedSentence] = []
    dropped: list[DroppedRecommendation] = []
    needs: list[str] = []
    self_checks: list[SelfCheck] = []
    need_checks: list[NeedCheck] = []
    message: str | None = None
    log: dict = {}
