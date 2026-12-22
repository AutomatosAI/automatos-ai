"""PRD-287 Wave 2 (R8): what counts as a price for a list refresh (``core.services.priced_routes``).

A price is an input and an output price that are both finite and not negative, with at least one above zero.
Anything else is no price: it never replaces a stored price, and a new row starts with its price empty, never
0. The same test holds on a stored row (``stored_price_is_usable``), on real Postgres (CI).
"""
from __future__ import annotations

import math

import pytest
from sqlalchemy import text

from core.services import priced_routes


@pytest.mark.parametrize("prices, usable", [
    ((0.002, 0.008), True), ((0, 0.01), True), ((0.01, 0), True),
    ((0, 0), False), ((0.0, 0.0), False), ((None, 0.01), False), ((0.01, None), False), ((None, None), False),
    ((-0.001, 0.01), False), ((math.inf, 0.01), False), ((math.nan, 0.01), False), (("x", 0.01), False),
])
def test_what_counts_as_a_price(prices, usable):
    assert priced_routes.usable_price(*prices) is usable


def test_a_route_with_a_usable_price_comes_back_as_it_was():
    values, insert_only = {"input_cost_per_1k_tokens": 0.002, "output_cost_per_1k_tokens": 0.008}, {"tags": []}

    assert priced_routes.settle_price(values, insert_only) == (values, insert_only, True)


def test_no_price_is_dropped_from_every_refresh_and_empty_on_a_new_row():
    values = {"display_name": "A", "input_cost_per_1k_tokens": 0.0, "output_cost_per_1k_tokens": 0.0,
              "pricing_updated_at": "now"}
    insert_only = {"tags": ["t"], "pricing_updated_at": "now"}

    settled_values, settled_new_row, priced = priced_routes.settle_price(values, insert_only)

    assert priced is False
    assert settled_values == {"display_name": "A"}  # a stored price is never replaced
    assert settled_new_row == {"tags": ["t"], "input_cost_per_1k_tokens": None, "output_cost_per_1k_tokens": None}
    assert values["input_cost_per_1k_tokens"] == 0.0  # the caller's dict is not changed


def test_a_stored_row_holds_a_price_by_the_same_test(db_session):
    from core.models.core import LLMModel

    rows = {"p-ok": "0.003, 0.015", "p-half-free": "0, 0.01", "p-zero": "0, 0", "p-null": "NULL, 0.01",
            "p-negative": "-0.001, 0.01", "p-inf": "CAST('Infinity' AS float), 0.01",
            "p-nan": "CAST('NaN' AS float), 0.01"}
    for model_id, prices in rows.items():
        db_session.execute(text(  # the prices are this test's own constants
            "INSERT INTO llm_models (provider, serving_provider, model_id, display_name, context_window, "
            "max_output_tokens, status, input_cost_per_1k_tokens, output_cost_per_1k_tokens) "
            f"VALUES ('prd287-price', 'prd287-price', :m, :m, 0, 0, 'active', {prices})"), {"m": model_id})

    usable = sorted(model_id for (model_id,) in db_session.query(LLMModel.model_id).filter(
        LLMModel.serving_provider == "prd287-price", priced_routes.stored_price_is_usable(LLMModel)))

    assert usable == ["p-half-free", "p-ok"]
