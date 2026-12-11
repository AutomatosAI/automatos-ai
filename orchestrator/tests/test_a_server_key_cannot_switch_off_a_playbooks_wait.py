"""A product's server key starting a Playbook run cannot switch off the Playbook's own wait.

The Run button's route (``POST /api/workflow-recipes/{id}/execute``) takes the body's
``wait_for_me`` as the run's own choice (F242). A person may switch the wait off for
one run. A server key holding ``playbooks:execute`` may ask a run to wait, but its
``false`` counts as left out: the Playbook's own setting decides, so a Playbook set to
wait still stops in Review for the owner's check.

These tests start the run through the real route and finish its card through the real
board bridge, as the F242 tests do (their workspace, Playbook and helpers are reused).
"""
from __future__ import annotations

from types import SimpleNamespace as NS

from tests.test_f242_b_a_run_from_the_run_button_waits_when_asked import (  # noqa: F401 (fixtures)
    _onboarding, _run_button, _the_run_ends, cafe,
)

KEY_ID = "sdk:example-key"


def _as_a_key(cafe):  # noqa: F811
    """The same workspace, the run started by a product's server key instead of a person."""
    from core.auth.server_key_gate import SDK_KEY_AUTH_TYPE

    key = NS(workspace_id=cafe.ws, user_id=KEY_ID, auth_type=SDK_KEY_AUTH_TYPE, user=NS(id=KEY_ID, email=None))
    return NS(**{**vars(cafe), "ctx": key})


def test_a_keys_false_leaves_a_waiting_playbook_waiting(cafe):  # noqa: F811
    key = _as_a_key(cafe)
    playbook = _onboarding(key, waits=True)

    run, card = _the_run_ends(key, playbook, _run_button(key, playbook, wait_for_me=False))

    assert "wait_for_me" not in run.execution_metadata
    assert (run.triggered_by, card.review_mode, card.status) == ("api_key", "human", "review")


def test_a_keys_true_still_asks_the_run_to_wait(cafe):  # noqa: F811
    key = _as_a_key(cafe)
    playbook = _onboarding(key)

    run, card = _the_run_ends(key, playbook, _run_button(key, playbook, wait_for_me=True))

    assert run.execution_metadata["wait_for_me"] is True
    assert card.status == "review"
