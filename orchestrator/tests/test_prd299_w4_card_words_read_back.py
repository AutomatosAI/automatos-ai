"""PRD-299 Wave 4: the key that asked reads a card's words back only with the scope that reads them.

A card's subject can carry what its action acts on: a member's name, or the opening words of a fact kept
about an end user. A key holding ``approvals:read`` reads its own approvals; the subject of such a card is
given only when the key also holds the scope that reads the thing itself (``SUBJECT_NAMES_A_PERSON``), and a
fixed sentence stands in its place otherwise. The card's parameters (ids only) are given either way.

No database, model or network.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from services.mcp_server.approval_views import (FACT_NOT_GIVEN, PERSON_NOT_NAMED, SUBJECT_NAMES_A_PERSON,
                                                _what_was_asked)

FORGET, REMOVE = "platform_delete_end_user_memory", "platform_remove_member"
SUBJECT = "Delete 'Allergic to peanuts; carries an injector' (a memory of end user cust-7)?"
PARAMS = {"end_user_id": "cust-7", "memory_id": "mem-1"}


def _asked(action, scopes):
    grant = SimpleNamespace(tool_name=action, question_md=SUBJECT, reason=SUBJECT, details={"params": PARAMS})
    return _what_was_asked(grant, SimpleNamespace(scopes=scopes))


@pytest.mark.parametrize("action, scope, without_it", [
    (FORGET, "memory:read", FACT_NOT_GIVEN),
    (REMOVE, "team:read", PERSON_NOT_NAMED),
])
def test_the_subject_is_given_only_with_the_scope_that_reads_it(action, scope, without_it):
    assert SUBJECT_NAMES_A_PERSON[action] == (scope, without_it)
    assert _asked(action, ("approvals:read", "memory:write", "team:write")) == {"subject": without_it,
                                                                               "params": PARAMS}
    assert _asked(action, ("approvals:read", scope)) == {"subject": SUBJECT, "params": PARAMS}


def test_the_sentence_in_its_place_carries_none_of_the_cards_words():
    for _scope, without_it in SUBJECT_NAMES_A_PERSON.values():
        assert "peanuts" not in without_it and "cust-7" not in without_it


def test_a_key_with_no_scopes_at_all_reads_the_sentence():
    assert _asked(FORGET, None)["subject"] == FACT_NOT_GIVEN


def test_every_other_cards_subject_is_given_as_it_was_asked():
    assert _asked("platform_delete_task", ("approvals:read",))["subject"] == SUBJECT


def test_each_action_named_is_one_a_key_is_offered_under_its_own_write_scope():
    from core.security.server_key_actions import OFFERED, SCOPE_OF

    for action, (scope, _without_it) in SUBJECT_NAMES_A_PERSON.items():
        assert action in OFFERED
        assert SCOPE_OF[action].split(":")[0] == scope.split(":")[0] and scope.endswith(":read")
