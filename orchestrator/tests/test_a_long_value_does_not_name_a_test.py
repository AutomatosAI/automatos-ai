"""A parametrized test is named for its values, and ``-v`` prints the name: a long text is named by its size
(``pytest_make_parametrize_id`` in conftest.py)."""
from __future__ import annotations

import pytest


@pytest.mark.parametrize("text", ["short", "x" * 5_000, b"x" * 6_000])
def test_a_long_value_is_named_by_its_size(request, text):
    named = "short" if text == "short" else f"text-of-{len(text)}"
    assert request.node.name == f"test_a_long_value_is_named_by_its_size[{named}]"
