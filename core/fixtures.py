import json
from datetime import date, timedelta
from pathlib import Path

from core.models import Customer, Product, Term

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures"


def _read(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_products(path: Path | None = None) -> list[Product]:
    return [Product(**d) for d in _read(path or FIXTURES_DIR / "products.json")]


def load_customers(path: Path | None = None) -> list[Customer]:
    """가상 고객의 진단일은 오늘에서 며칠 전인지로 적혀 있다. 날짜로 적으면 기한이 지나 시연이 멈춘다."""
    customers = []
    for d in _read(path or FIXTURES_DIR / "customers.json"):
        days = d.pop("diagnosed_days_ago", None)
        customers.append(Customer(**d, diagnosed_on=None if days is None else date.today() - timedelta(days=days)))
    return customers


def load_terms() -> list[Term]:
    return [Term(**d) for d in _read(FIXTURES_DIR / "terms.json")]


def get_customer(customer_id: str) -> Customer:
    for customer in load_customers():
        if customer.customer_id == customer_id:
            return customer
    raise KeyError(customer_id)
