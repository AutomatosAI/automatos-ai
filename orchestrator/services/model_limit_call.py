"""The owner's limit stops calls too (PRD-287 D21, US-401).

While a workspace is limited to chosen models, an agent on a model outside its list cannot run: its call
is refused with the limit's sentence before a client is built. ``LLMManager._credit_gate`` asks
``refuse_outside_the_limit`` beside the check that refuses a model with no row it may run on
(``own_server_models.refuse_a_model_not_added``), for the workspace the call is priced for
(``usage_tracker.calling_workspace``), on its credit gate's thread: never on the event loop.

What is judged is the route the call goes out on. It is inside the limit when it is a listed model's own
route, or the OpenRouter route an agent on a listed model falls back to (``model_limit.allowed_routes``).
A call the manager built from the install's settings (a service model: summaries, titles, the planner) is
the install's choice, not the workspace's, and is not judged; nor is a call no source ties to a workspace.

A short cache keeps a call from reading the database for it: each workspace's answer (switch and list) is
remembered for ``REMEMBER_SECONDS``, keyed by that workspace alone, so one workspace's answer is never
served to another. The routes that change the switch or the list clear the workspace's entry when they
commit (``forget``); another process keeps its entry until it runs out. A failed read is never
remembered. It serves the workspace's last answer while that is recent (``answer_for``,
``STALE_SECONDS``), and refuses the call where it has none or only an older one.

A turn the install's power mode sends to the install's own tier model (Light, Max) is judged like any
other call of the workspace's agents, on the route it goes out on: a mode is not a way round the list.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, Optional, Tuple
from uuid import UUID

from core.llm.own_server_models import as_uuid
from services import model_limit

logger = logging.getLogger(__name__)

REMEMBER_SECONDS = 30.0
RETRY_SECONDS = 5.0  # how long a failed read waits before the database is asked again
STALE_SECONDS = 120.0  # the oldest answer a failed read may still serve, counted from when it was read
CHECK_FAILED = ("Whether {model} is on this workspace's list of chosen models could not be checked just now. "
                "Try again.")


class ModelOutsideLimit(ValueError):
    """A call for a model outside the workspace's limit. The message is for the person."""


@dataclass(frozen=True)
class LimitAnswer:
    """One workspace's switch, and the routes a call may take while it is on."""

    limited: bool
    allowed: FrozenSet[model_limit.Route] = frozenset()


# workspace → (expires at, answer, read at)
_remembered: Dict[UUID, Tuple[float, LimitAnswer, float]] = {}


def _open_session() -> Any:
    from core.database.database import SessionLocal

    return SessionLocal()


def read_answer(workspace: UUID) -> LimitAnswer:
    """``workspace``'s switch and, when on, its allowed routes, read in a session of its own."""
    db = _open_session()
    try:
        if not model_limit.is_limited(db, workspace):
            return LimitAnswer(limited=False)
        return LimitAnswer(limited=True, allowed=model_limit.allowed_routes(model_limit.listed_routes(db, workspace)))
    finally:
        db.close()


def answer_for(workspace: UUID) -> LimitAnswer:
    """``workspace``'s answer, from the cache while it is fresh, else read and remembered.

    A read that fails serves the last answer this process read for the workspace, while that answer is no
    older than ``STALE_SECONDS``, and waits ``RETRY_SECONDS`` before the database is asked again: a short
    database fault neither stops the workspace's calls nor is retried on every one of them. An answer older
    than that is never served: the failure is raised, as it is with nothing remembered, and the caller
    refuses the call. So an old "not limited" cannot outlive a fault by more than ``STALE_SECONDS``."""
    remembered = _remembered.get(workspace)
    now = time.monotonic()
    if remembered is not None and remembered[0] > now:
        return remembered[1]
    try:
        answer = read_answer(workspace)
    except Exception:
        if remembered is None or now - remembered[2] > STALE_SECONDS:
            raise
        logger.exception("Could not read the model limit of workspace %s; its last answer is served", workspace)
        _remembered[workspace] = (now + RETRY_SECONDS, remembered[1], remembered[2])
        return remembered[1]
    _remembered[workspace] = (now + REMEMBER_SECONDS, answer, now)
    return answer


def forget(workspace_id: Any) -> None:
    """Drop what this process remembers for ``workspace_id``: its switch or its list changed."""
    workspace = as_uuid(workspace_id)
    if workspace is not None:
        _remembered.pop(workspace, None)


def _call_route(llm_config: Any) -> Tuple[Optional[str], Optional[str]]:
    provider = getattr(getattr(llm_config, "provider", None), "value", None)
    return provider, getattr(llm_config, "model", None)


def refuse_outside_the_limit(llm_config: Any, workspace_id: Any, from_settings: bool = False) -> None:
    """Raise ``ModelOutsideLimit`` for a call ``workspace_id`` makes on a model outside its limit.

    Passes untouched: a call built from the install's settings (``from_settings``), a call with no
    workspace or no config, and every call while the workspace's limit is off. Reads the database only
    when the workspace's answer is not remembered: run it off the event loop (``LLMManager`` runs it on its
    credit gate's thread)."""
    workspace = as_uuid(workspace_id)
    if from_settings or workspace is None or llm_config is None:
        return
    provider, model_id = _call_route(llm_config)
    try:
        answer = answer_for(workspace)
    except Exception as exc:
        logger.exception("Could not read the model limit of workspace %s", workspace)
        raise ModelOutsideLimit(CHECK_FAILED.format(model=model_id or "this model")) from exc
    if not answer.limited or model_limit.allows(answer.allowed, provider, model_id):
        return
    raise ModelOutsideLimit(model_limit.outside_limit_sentence(provider, model_id))


__all__ = [
    "CHECK_FAILED", "REMEMBER_SECONDS", "RETRY_SECONDS", "STALE_SECONDS", "LimitAnswer", "ModelOutsideLimit", "answer_for", "forget",
    "read_answer", "refuse_outside_the_limit",
]
