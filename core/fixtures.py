import json
from pathlib import Path

from core.models import Customer, Product

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures"


def _read(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_products(path: Path | None = None) -> list[Product]:
    return [Product(**d) for d in _read(path or FIXTURES_DIR / "products.json")]


def load_customers(path: Path | None = None) -> list[Customer]:
    return [Customer(**d) for d in _read(path or FIXTURES_DIR / "customers.json")]


def get_customer(customer_id: str) -> Customer:
    for customer in load_customers():
        if customer.customer_id == customer_id:
            return customer
    raise KeyError(customer_id)
