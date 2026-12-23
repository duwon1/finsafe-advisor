from typing import Literal

from pydantic import BaseModel, Field

RiskType = Literal["안정형", "안정추구형", "위험중립형", "적극투자형", "공격투자형"]
ProductType = Literal["퇴직연금", "주식형", "재간접", "채권형", "단기금융", "파생형"]
RiskPreference = Literal["높게", "낮게"]
Status = Literal["추천", "추가 질문", "진단 요청", "추천 없음", "오류"]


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


class ConsultResult(BaseModel):
    status: Status
    customer_id: str
    question: str
    conditions: Conditions | None = None
    exclusions: list[Exclusion] = []
    recommendations: list[Recommendation] = []
    removed_sentences: list[RemovedSentence] = []
    dropped: list[DroppedRecommendation] = []
    message: str | None = None
    log: dict = {}
