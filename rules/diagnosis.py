"""저장된 투자성향 진단 결과를 다시 써도 되는지.

금융투자협회 표준투자권유준칙(2026-04-09 개정) 회사참고사항 8-1은 투자를 권할 때마다 기존 정보를 보여 주고 바뀌었는지
확인받게 한다. 다시 쓸 수 있는 기간은 회사가 정한다: 우리은행 12개월, KB국민은행 2년(2026-12-23 확인). 더 엄격한 쪽을 쓴다.
"""
from calendar import monthrange
from datetime import date
from typing import Literal

from core.models import Customer

VALID_MONTHS = 12


def diagnosis_state(customer: Customer, today: date) -> Literal["있음", "없음", "기한 지남"]:
    on = customer.diagnosed_on
    if customer.risk_type is None or on is None:
        return "없음"
    years, month = divmod(on.month - 1 + VALID_MONTHS, 12)
    year, month = on.year + years, month + 1
    last = date(year, month, min(on.day, monthrange(year, month)[1]))
    return "있음" if today <= last else "기한 지남"
