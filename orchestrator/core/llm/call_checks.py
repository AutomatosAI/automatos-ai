"""The model checks a call passes before a client is built (PRD-285, PRD-287).

``LLMManager._credit_gate`` asks them in one place, on its gate's thread (never on the event loop), for
the workspace the call is priced for (``usage_tracker.calling_workspace``):

1. the call has a row it may run on (``own_server_models.refuse_a_model_not_added``);
2. the model is inside the owner's limit, while the workspace has one
   (``model_limit_call.refuse_outside_the_limit``, PRD-287 D21).

Each raises its own error, whose message is the person's sentence. Both are looked up on their modules
when the call is made, so a test can stand in for either.
"""
from __future__ import annotations

from typing import Any


def refuse_a_call_it_may_not_make(llm_config: Any, workspace_id: Any, is_byok: bool, from_settings: bool) -> None:
    """Raise ``ModelNotAdded`` or ``ModelOutsideLimit`` for a call ``workspace_id`` may not make.

    ``from_settings`` says the manager built the call from the install's settings (a service model): the
    install's choice, which the workspace's limit does not judge."""
    from core.llm import own_server_models
    from services import model_limit_call

    own_server_models.refuse_a_model_not_added(llm_config, workspace_id, is_byok)
    model_limit_call.refuse_outside_the_limit(llm_config, workspace_id, from_settings)


__all__ = ["refuse_a_call_it_may_not_make"]
