from datetime import date

import pytest

from rules.diagnosis import diagnosis_state


@pytest.mark.parametrize("today, state", [
    (date(2026, 1, 15), "있음"), (date(2027, 1, 15), "있음"), (date(2027, 1, 16), "기한 지남")])
def test_result_can_be_reused_for_twelve_months(customer_by_id, today, state):
    customer = customer_by_id["C-B"].model_copy(update={"diagnosed_on": date(2026, 1, 15)})
    assert diagnosis_state(customer, today) == state


def test_result_from_a_leap_day_ends_on_the_last_day_of_february(customer_by_id):
    customer = customer_by_id["C-B"].model_copy(update={"diagnosed_on": date(2028, 2, 29)})
    assert [diagnosis_state(customer, d) for d in (date(2029, 2, 28), date(2029, 3, 1))] == ["있음", "기한 지남"]


def test_missing_result_or_date_cannot_be_used(customer_by_id):
    assert diagnosis_state(customer_by_id["C-D"], date(2026, 12, 23)) == "없음"
    assert diagnosis_state(customer_by_id["C-B"].model_copy(update={"diagnosed_on": None}), date(2026, 12, 23)) == "없음"


def test_demo_customers_never_expire(customer_by_id):
    """진단일을 날짜로 적어 두면 1년 뒤에 시연이 멈춘다."""
    assert all(diagnosis_state(customer_by_id[c], date.today()) == "있음" for c in ("C-A", "C-B", "C-C"))
