"""A first key gets Auto running (PRD-287 §4.6, US-402: R13, R14, D8).

When a workspace's key is saved and passes (the Save, and a Test that passes), and the model Auto runs on in
that workspace cannot be called (its provider has no working key and no fallback serves it, or its key was
refused: ``model_fallback.call_state``), Auto's row moves to that provider's suggested model (R12) and is
marked as the workspace's own choice (``auto_model_sync.workspace_choice_model_config``), so a later change
of the install's default does not move it again. An Auto that can run is never moved.

The move obeys every rule Auto's ordinary save obeys: the same check is called
(``api.orchestrator_model_check.validate_orchestrator_model``: the catalogue, the install lock, Auto's seat
policy, the owner's limit, a deployment's key, the callable rule), and the model must do tool calling
(R14, ``model_choice.tool_calling_note``). When it does not, or the provider has no suggested model, nothing
moves and the answer says Auto still needs a model, with the reason.

The key is saved and committed before any of this runs. A failure inside the move is logged, rolled back
and answered as "not moved" with a plain reason: it never undoes the key.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Optional

from fastapi import HTTPException
from sqlalchemy.orm import Session
from sqlalchemy.orm.attributes import flag_modified

from core.llm.auto_model_sync import workspace_choice_model_config
from core.llm.no_key import provider_label
from core.llm.suggested_models import suggested_row
from services import provider_access
from services.model_choice import CONFIG_MODEL_ID, CONFIG_PROVIDER, PURPOSE_AUTO, tool_calling_note
from services.model_fallback import call_state, slug_of
from services.orchestrator_auto_agent import auto_llm_view, auto_row

logger = logging.getLogger(__name__)

# What happened to Auto (``AutoMove.code``). Stable words the screens read.
CODE_MOVED = "moved"                       # Auto moved to the provider's suggested model
CODE_CAN_RUN = "auto_can_run"              # Auto's model can be called: never moved
CODE_NO_SUGGESTED = "no_suggested_model"   # the provider has no active suggested model: nothing moved
CODE_REFUSED = "refused"                   # a rule Auto's save obeys bars the suggested model: nothing moved
CODE_NO_AUTO = "no_auto"                   # the workspace has no Auto row yet: nothing moved
CODE_FAILED = "failed"                     # the move failed; logged, nothing moved, the key stands

STILL_NEEDS = "Auto still needs a model: {reason}"
NO_SUGGESTED = "{provider} has no suggested model in this install's catalogue yet."
NO_AUTO = "This workspace has no Auto yet."
FAILED = "Auto could not be moved just now. Your key is saved. Choose Auto's model in Settings → Models."


@dataclass(frozen=True)
class AutoMove:
    """What a passing key did to Auto: moved or not, why (a code), the model, and a sentence when it did
    not move although it cannot run. On ``CODE_CAN_RUN``, ``suggested_provider`` and ``suggested_model_id``
    carry a validated 1-click switch offer when the new key unlocks a different default model (PRD-322 D6)."""

    moved: bool
    code: str
    provider: Optional[str] = None
    model_id: Optional[str] = None
    reason: Optional[str] = None
    suggested_provider: Optional[str] = None
    suggested_model_id: Optional[str] = None


def auto_move_refusal(db: Session, workspace_id: Any, model: Any) -> Optional[str]:
    """The sentence a move of Auto to ``model`` (a catalogue row) is refused with, or None: Auto's own save's
    check (``validate_orchestrator_model``), then tool calling (R14)."""
    from api.orchestrator_model_check import validate_orchestrator_model

    try:
        validate_orchestrator_model(db, workspace_id, {CONFIG_PROVIDER: model.serving_provider,
                                                       CONFIG_MODEL_ID: model.model_id})
    except HTTPException as exc:
        return str(exc.detail)
    note = tool_calling_note(model, PURPOSE_AUTO)
    return note.message if note is not None else None


def checked_auto_move(db: Session, workspace_id: Any, auto: Any, model: Any) -> Optional[str]:
    """Move ``auto`` to ``model`` when Auto's save would take it, marked as the workspace's choice, in the
    session (nothing committed); the refusal's sentence when it would not, and nothing changed."""
    refusal = auto_move_refusal(db, workspace_id, model)
    if refusal is not None:
        return refusal
    route = {CONFIG_PROVIDER: model.serving_provider, CONFIG_MODEL_ID: model.model_id}
    auto.model_config = workspace_choice_model_config(auto.model_config or {}, route)
    flag_modified(auto, "model_config")
    return None


def auto_route(auto: Any) -> tuple:
    """(provider, model id) Auto runs on, as Settings → Orchestrator shows it."""
    view = auto_llm_view(auto.model_config or {})
    return view[CONFIG_PROVIDER], view[CONFIG_MODEL_ID]


def _suggested_switch_offer(
    db: Session, workspace_id: Any, provider: str, now_provider: str, now_model: str
) -> tuple[Optional[str], Optional[str]]:
    """Return a validated ``(provider, model_id)`` switch offer when ``provider`` unlocks a different model."""
    slug = slug_of(provider)
    target = suggested_row(db, slug, active_only=True)
    if target is None or target.workspace_id is not None:
        return None, None
    if slug_of(target.serving_provider) == slug_of(now_provider) and target.model_id == now_model:
        return None, None
    if auto_move_refusal(db, workspace_id, target) is not None:
        db.rollback()
        return None, None
    return target.serving_provider, target.model_id


def _move(db: Session, workspace_id: Any, provider: str) -> AutoMove:
    """R13 and R14 for a key of ``provider`` that passed: the move, committed, or why not."""
    auto = auto_row(db, workspace_id)
    if auto is None:
        return AutoMove(moved=False, code=CODE_NO_AUTO, reason=STILL_NEEDS.format(reason=NO_AUTO))
    now_provider, now_model = auto_route(auto)
    access = provider_access.workspace_provider_access(db, workspace_id)
    if call_state(now_provider, now_model, access).served:
        sug_provider, sug_model = _suggested_switch_offer(db, workspace_id, provider, now_provider, now_model)
        return AutoMove(
            moved=False,
            code=CODE_CAN_RUN,
            provider=now_provider,
            model_id=now_model,
            suggested_provider=sug_provider,
            suggested_model_id=sug_model,
        )
    slug = slug_of(provider)
    target = suggested_row(db, slug, active_only=True)
    if target is None or target.workspace_id is not None:
        return AutoMove(moved=False, code=CODE_NO_SUGGESTED,
                        reason=STILL_NEEDS.format(reason=NO_SUGGESTED.format(provider=provider_label(slug))))
    refusal = checked_auto_move(db, workspace_id, auto, target)
    if refusal is not None:
        db.rollback()  # a catalogue row a lookup made on the way is not kept
        return AutoMove(moved=False, code=CODE_REFUSED, provider=target.serving_provider, model_id=target.model_id,
                        reason=STILL_NEEDS.format(reason=refusal))
    db.commit()
    logger.info("A passing %s key moved Auto in workspace %s from %s/%s to %s/%s", slug, workspace_id,
                now_provider, now_model, target.serving_provider, target.model_id)
    return AutoMove(moved=True, code=CODE_MOVED, provider=target.serving_provider, model_id=target.model_id)


def roll_back(db: Session) -> None:
    """Roll the session back after a failure; a rollback that fails too is logged."""
    try:
        db.rollback()
    except Exception:  # noqa: BLE001 — logged; the caller already answers a failure
        logger.exception("The session could not be rolled back after a failed model move")


def move_auto_after_key(db: Session, workspace_id: Any, provider: str) -> AutoMove:
    """R13: after a key of ``provider`` passed in ``workspace_id`` (saved and committed already), move Auto
    when it cannot run. Never raises: a failure is logged, rolled back and answered as not moved."""
    try:
        return _move(db, workspace_id, provider)
    except Exception:  # noqa: BLE001 — logged; the key stays saved, the answer says Auto did not move
        logger.exception("Auto could not be moved after a %s key passed in workspace %s", provider, workspace_id)
        roll_back(db)
        return AutoMove(moved=False, code=CODE_FAILED, reason=FAILED)


__all__ = [
    "CODE_CAN_RUN", "CODE_FAILED", "CODE_MOVED", "CODE_NO_AUTO", "CODE_NO_SUGGESTED", "CODE_REFUSED", "FAILED",
    "NO_AUTO", "NO_SUGGESTED", "STILL_NEEDS", "AutoMove", "auto_move_refusal", "auto_route", "checked_auto_move",
    "move_auto_after_key", "roll_back",
]
