"""PRD-287 US-502: a refusal of a call's parameters never repeats a name or a value shaped like a key.

- The refusal's text (its list of names, its lines, its "Call it like this" example) and its log line show
  a fixed placeholder where the call carried a key, as a name or as a value, for a dispatched call and for
  a direct one.
- A parameter with a leading underscore is the caller's unless the executor sets it itself
  (``SERVER_PARAMS``): the key-shape scan and the undeclared check both read it.
- A receipt's subject never falls back to a value shaped like a key.
"""
from __future__ import annotations

import logging

import pytest

from consumers.chatbot.receipts import _subject
from modules.tools.discovery import get_action_registry
from modules.tools.execution.key_card import SHOW_KEY_CARD, key_shaped_parameter
from modules.tools.execution.refusal_masking import KEY_PLACEHOLDER, masked
from modules.tools.execution.server_params import SERVER_PARAMS
from modules.tools.execution.unified_executor import (
    VIA_DIRECT_CALL,
    VIA_DISPATCHER,
    undeclared_params,
    undeclared_params_refusal,
)

MADE_UP_KEY = "sk-" + "ab12" * 4   # made up at run time: the shape of a key, never one


@pytest.fixture
def action():
    return get_action_registry().get(SHOW_KEY_CARD)


def _refuse(action, params, via, caplog):
    with caplog.at_level(logging.DEBUG):
        return undeclared_params_refusal(SHOW_KEY_CARD, action, params, "t-1", via)


@pytest.mark.parametrize("via", [VIA_DISPATCHER, VIA_DIRECT_CALL])
def test_a_close_name_with_a_key_value_never_repeats_it_in_the_example(action, caplog, via):
    refused = _refuse(action, {"provider_key": MADE_UP_KEY}, via, caplog)
    assert refused and "did you mean 'provider'" in refused
    assert f'"provider": "{KEY_PLACEHOLDER}"' in refused
    assert MADE_UP_KEY not in refused and MADE_UP_KEY not in caplog.text


def test_a_declared_value_that_is_a_key_is_masked_in_the_example(action, caplog):
    refused = _refuse(action, {"provider": MADE_UP_KEY, "provider_key": "openai"}, VIA_DISPATCHER, caplog)
    assert refused and "Call it like this" in refused
    assert MADE_UP_KEY not in refused and MADE_UP_KEY not in caplog.text


def test_a_key_as_a_name_is_replaced_in_the_text_and_the_log(action, caplog):
    refused = _refuse(action, {"provider": "openai", MADE_UP_KEY: "x"}, VIA_DISPATCHER, caplog)
    assert refused and KEY_PLACEHOLDER in refused
    assert MADE_UP_KEY not in refused and MADE_UP_KEY not in caplog.text
    assert any(KEY_PLACEHOLDER in record.getMessage() for record in caplog.records)


def test_a_key_inside_a_nested_value_is_masked():
    assert masked({"a": [MADE_UP_KEY, "fine"], MADE_UP_KEY: 1}) == {"a": [KEY_PLACEHOLDER, "fine"],
                                                                   KEY_PLACEHOLDER: 1}


def test_an_underscore_name_is_the_callers_unless_the_executor_sets_it(action, caplog):
    assert key_shaped_parameter({"provider": "openai", "_x": MADE_UP_KEY}) == "_x"
    assert key_shaped_parameter({"provider": "openai", "_driving_user_id": MADE_UP_KEY}) is None
    assert "_driving_user_id" in SERVER_PARAMS and "_agent_id" in SERVER_PARAMS
    assert undeclared_params(action, {"provider": "openai", "_x": MADE_UP_KEY}) == ["_x"]
    assert undeclared_params(action, {"provider": "openai", "_x": "fine", "_turn_id": "t"}) == []
    refused = _refuse(action, {"provider": "openai", "_x": MADE_UP_KEY}, VIA_DISPATCHER, caplog)
    assert refused and MADE_UP_KEY not in refused and MADE_UP_KEY not in caplog.text


def test_a_receipts_subject_never_takes_a_key_shaped_value():
    assert _subject([], {"name": MADE_UP_KEY, "title": "Quarterly plan"}) == "Quarterly plan"
    assert _subject([], {"name": MADE_UP_KEY}) == ""
    assert _subject([{"title": MADE_UP_KEY}], {"name": "Analyst"}) == "Analyst"
