import os

import pytest

from core.fixtures import load_customers, load_products


def pytest_collection_modifyitems(config, items):
    if os.environ.get("RUN_OLLAMA_TESTS") == "1":
        return
    skip = pytest.mark.skip(reason="RUN_OLLAMA_TESTS=1 일 때만 실행")
    for item in items:
        if "ollama" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def products():
    return load_products()


@pytest.fixture
def product_by_id(products):
    return {p.product_id: p for p in products}


@pytest.fixture
def customer_by_id():
    return {c.customer_id: c for c in load_customers()}
