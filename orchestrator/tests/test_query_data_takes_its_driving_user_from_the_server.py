"""platform_query_data takes the person it runs for from the server, never from the call.

The handler passes ``_user_id`` to the NL2SQL service, whose audit row records it. The executor now strips a
``_user_id`` the call names and puts back the caller context's ``user_id``, as it does for the memory actions;
with no person behind the turn the call carries none.
"""
from __future__ import annotations

from modules.tools.discovery.platform_executor import _kept_with_the_memory

ACTION = "platform_query_data"
CALL = {"question": "How many orders came in last week?", "_user_id": "user_named_in_the_call"}


def test_the_driving_user_replaces_a_user_named_in_the_call():
    params = _kept_with_the_memory(ACTION, CALL, {"user_id": "user_driving"})

    assert params["_user_id"] == "user_driving" and params["question"] == CALL["question"]
    assert CALL["_user_id"] == "user_named_in_the_call"


def test_a_turn_nobody_drives_carries_no_user():
    assert "_user_id" not in _kept_with_the_memory(ACTION, CALL, None)
