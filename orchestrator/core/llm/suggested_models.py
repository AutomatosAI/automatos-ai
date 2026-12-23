"""One suggested model for each provider (PRD-287 R12, US-205).

A provider's suggested model is an ``llm_models`` row of the install (no workspace) marked ``is_suggested``.
Automatos names one for each provider in each release (``core/seeds/seed_suggested_models.py``), a system
admin can change it, or clear it back to the release's suggestion (``api/suggested_models.py``), and under an install lock it is the lock's
default model (``core/llm/bedrock_catalog.py``, ``core/llm/own_server_lock.py``). A catalogue refresh never
moves or removes a mark on an active row. After a refresh that brought models it applies the release's name
for that provider (``suggest_after_refresh``), so a name lands when its row arrives, not only at the release's
seed. Later waves read it: the popup marks it, and Auto moves to it when a first key is saved.

**At most one for each serving provider.** The database holds it with a partial unique index
(``model_catalog_columns.one_suggested_per_provider``), and every writer here unmarks the provider's other
row and flushes before it marks the new one, so the two never meet in the index. "Provider" is the serving
provider: Claude served by Anthropic and by OpenRouter are two routes, each in its own provider's count.

A row of a workspace (a model a workspace named on its own server) is never suggested.

**This release's names** (``RELEASE_SUGGESTED_MODELS``) are the owner's (PRD-287 D18, approved 2 Dec 2026):
for each provider, its current mid-priced model that does tool calling, since this is the model Auto moves
to. They were read from OpenRouter's and NVIDIA's public lists on that day. HuggingFace, Bedrock, Azure and
a model server get none: their names are old, differ by region, or are the customer's own.

``seed_one`` is the one rule that applies a name. It marks the named row where the provider has no active
suggested model, so an admin's active choice stands. A mark still on a name an EARLIER release carried
(``EARLIER_RELEASE_NAMES``) was set by a release, not chosen by an admin, so this release's name replaces
it once its own row is in the catalogue. A release that changes a provider's name adds the old one there.
"""
from __future__ import annotations

import logging
from typing import Callable, Dict, Optional, Tuple, TypeVar

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Query, Session

from core.llm import providers as registry
from core.models.core import LLMModel

logger = logging.getLogger(__name__)
T = TypeVar("T")

ACTIVE = "active"

# (serving provider, model id): this release's suggested model for each provider it names (PRD-287 D18).
RELEASE_SUGGESTED_MODELS: Tuple[Tuple[str, str], ...] = (
    ("anthropic", "claude-sonnet-5-5"),
    ("openai", "gpt-6.2-sol"),
    ("google", "gemini-4-hydrogen"),
    ("deepseek", "deepseek-v4.1-flash"),
    ("grok", "grok-4.7"),
    ("openrouter", "anthropic/claude-sonnet-5.5"),
    ("nvidia", "nvidia/nemotron-3-ultra-550b-a55b"),
)
# serving provider -> the names earlier releases carried for it. A mark still on one of them is a release's,
# so this release's name replaces it. Empty until a release changes a name.
EARLIER_RELEASE_NAMES: Dict[str, Tuple[str, ...]] = {}

# What applying a release's name did.
SET = "set"                  # the provider had none, or an inactive one: the named model is marked
KEPT = "kept"                # the provider's suggested model is active: left as it is
NOT_IN_CATALOGUE = "not_in_catalogue"  # the named model has no active row of the install yet: nothing marked
NOT_NAMED = "not_named"      # the release names no model for this provider
NOTHING_REFRESHED = "nothing_refreshed"  # the refresh failed, was skipped or brought no model: nothing applied
FAILED = "failed"            # applying the name failed: logged, the refresh stands

REFRESH_COMPLETED = "completed"  # a catalogue refresh's ``status`` when it ran to the end

# Why a change is refused: stable words the route maps to a status.
UNKNOWN_PROVIDER = "unknown_provider"
NOT_ACTIVE = "not_active"
LOCKED = "locked"
CHANGED_MEANWHILE = "changed_meanwhile"

UNKNOWN_PROVIDER_SENTENCE = "{provider} is not a chat provider of this install."
NOT_ACTIVE_SENTENCE = "{model_id} is not an active model of {provider} in this install's catalogue."
LOCKED_SENTENCE = (
    "This install is locked to its administrator's models, so each provider's suggested model is the "
    "lock's default model and is set where the lock is set."
)
CHANGED_MEANWHILE_SENTENCE = "The suggested model for {provider} changed at the same time. Try again."


class SuggestedModelRefused(ValueError):
    """A change to a provider's suggested model that is refused. ``reason`` is one of the stable words
    above; the message is safe to show and holds no internals."""

    def __init__(self, message: str, reason: str) -> None:
        super().__init__(message)
        self.reason = reason


def _provider_rows(db: Session, provider: str) -> Query:
    """Every row a provider serves, the install's and any workspace's."""
    return db.query(LLMModel).filter(LLMModel.serving_provider == provider)


def suggested_row(db: Session, provider: str, active_only: bool = False) -> Optional[LLMModel]:
    """The provider's suggested row, or None. With ``active_only`` a suggested row that is no longer
    active (retired by a refresh, or set inactive by a lock) counts as none."""
    query = _provider_rows(db, provider).filter(LLMModel.is_suggested.is_(True))
    if active_only:
        query = query.filter(LLMModel.status == ACTIVE)
    return query.first()


def active_install_row(db: Session, provider: str, model_id: str) -> Optional[LLMModel]:
    """The install's active row for ``model_id`` on ``provider``: the only kind of row that may be suggested."""
    return (_provider_rows(db, provider)
            .filter(LLMModel.model_id == model_id, LLMModel.workspace_id.is_(None), LLMModel.status == ACTIVE)
            .first())


def clear_suggested(db: Session, provider: str, keep_model_id: Optional[str] = None) -> int:
    """Unmark the provider's suggested row, unless it is the install's row for ``keep_model_id``, and flush,
    so a row marked next never meets it in the one-per-provider index. Returns how many rows were unmarked.
    Commits nothing."""
    marked = _provider_rows(db, provider).filter(LLMModel.is_suggested.is_(True)).all()
    unmarked = [row for row in marked if not (row.model_id == keep_model_id and row.workspace_id is None)]
    for row in unmarked:
        row.is_suggested = False
    db.flush()
    return len(unmarked)


def mark_suggested(db: Session, row: LLMModel) -> None:
    """Make ``row`` its provider's suggested model: the provider's other row is unmarked first. Flushes,
    commits nothing; the seed and the lock's sync commit with the rest of their work."""
    clear_suggested(db, row.serving_provider, keep_model_id=row.model_id)
    row.is_suggested = True
    db.flush()


def keep_in_step_with_lock(db: Session, row: LLMModel, is_lock_default: bool) -> None:
    """Under an install lock the lock's default model is its provider's suggested model, and no other
    row of that provider is."""
    if is_lock_default:
        mark_suggested(db, row)
    else:
        row.is_suggested = False


def seed_one(db: Session, provider: str, model_id: str) -> str:
    """Mark ``model_id`` as ``provider``'s suggested model where the provider has no active one, or where
    its active one is still a name an earlier release carried (``EARLIER_RELEASE_NAMES``). Returns ``SET``,
    ``KEPT`` or ``NOT_IN_CATALOGUE``. Flushes, commits nothing."""
    current = suggested_row(db, provider, active_only=True)
    if current is not None and current.model_id not in EARLIER_RELEASE_NAMES.get(provider, ()):
        return KEPT
    row = active_install_row(db, provider, model_id)
    if row is None:
        return KEPT if current is not None else NOT_IN_CATALOGUE
    mark_suggested(db, row)
    return SET


def release_model_id(provider: str) -> Optional[str]:
    """The model this release names for ``provider`` (a serving provider's slug), or None."""
    return dict(RELEASE_SUGGESTED_MODELS).get(provider)


def apply_release_suggestion(db: Session, provider: str) -> str:
    """``seed_one`` with this release's name for ``provider``; ``NOT_NAMED`` when the release names none.
    Flushes, commits nothing."""
    model_id = release_model_id(provider)
    if model_id is None:
        return NOT_NAMED
    return seed_one(db, provider, model_id)


def _install_locked() -> bool:
    from core.llm.model_policy_install import current_install_policy

    return current_install_policy() is not None


def _brought_models(result: object) -> bool:
    """A refresh that ran to the end and wrote at least one model. A failed refresh raises before this is
    asked; a skipped one (no key, a lock) or an empty list answers no."""
    return (isinstance(result, dict) and result.get("status") == REFRESH_COMPLETED
            and bool(result.get("models_synced")))


def suggest_after_refresh(db: Session, provider: str, result: object) -> str:
    """After ``provider``'s catalogue refresh, apply this release's name for it, by ``seed_one``'s rule.

    Applied only after a refresh that brought models, and never under an install lock (the lock's default
    is the suggested model there). It holds for a refresh made with a workspace's own key too: marking a row
    is not a change of its state (R9 is about ``status``). It never moves or removes a mark on an active row.
    The refresh has committed its own work before this runs; the mark is written in a savepoint and
    committed on its own, so a failure here is logged and never fails or undoes the refresh. Two refreshes
    of one provider that mark at the same moment meet the one-per-provider index: the second one's
    savepoint is rolled back and it answers ``KEPT``, the first one's mark standing."""
    if not _brought_models(result):
        return NOTHING_REFRESHED
    if release_model_id(provider) is None:
        return NOT_NAMED
    try:
        if _install_locked():
            return LOCKED
        with db.begin_nested():
            outcome = apply_release_suggestion(db, provider)
    except IntegrityError:
        logger.warning("Another refresh marked the suggested model for %s first; this one keeps it", provider)
        return KEPT
    except Exception:  # noqa: BLE001 — logged; the refresh stands without the mark
        logger.exception("The release's suggested model for %s could not be applied after its refresh", provider)
        return FAILED
    return _commit_the_mark(db, provider, outcome)


def _commit_the_mark(db: Session, provider: str, outcome: str) -> str:
    try:
        db.commit()
    except Exception:  # noqa: BLE001 — logged; only the mark is lost, the refresh committed before it
        logger.exception("The release's suggested model for %s could not be saved after its refresh", provider)
        db.rollback()
        return FAILED
    if outcome == SET:
        logger.info("The suggested model for %s is now this release's %s, after its refresh",
                    provider, release_model_id(provider))
    return outcome


def provider_slug(provider: str) -> str:
    """The registry slug of a chat provider, by its slug or any name it has been stored under; refused for
    any other name."""
    spec = registry.get_spec(provider)
    if spec is None or not spec.chat:
        raise SuggestedModelRefused(UNKNOWN_PROVIDER_SENTENCE.format(provider=provider), UNKNOWN_PROVIDER)
    return spec.slug


def _refuse_under_a_lock() -> None:
    if _install_locked():
        raise SuggestedModelRefused(LOCKED_SENTENCE, LOCKED)


def _in_one_transaction(db: Session, provider: str, change: Callable[[], T]) -> T:
    """Run ``change`` and commit it, or roll all of it back; returns what ``change`` returned. A second
    change to the same provider made at the same moment meets the one-per-provider index and is refused,
    never half applied."""
    try:
        done = change()
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        logger.warning("The suggested model for %s changed at the same time; this change was rolled back", provider)
        raise SuggestedModelRefused(CHANGED_MEANWHILE_SENTENCE.format(provider=provider), CHANGED_MEANWHILE) from exc
    except Exception:
        db.rollback()
        logger.exception("The suggested model for %s could not be saved", provider)
        raise
    return done


def _recorded(db: Session, action: str, provider: str, now: Optional[LLMModel]) -> Optional[LLMModel]:
    """``now``, with the admin's choice in the audit log of the workspace they were in (PRD-313)."""
    from core.workspaces.audit import AuditService
    from core.workspaces.audit_actor import request_workspace

    workspace_id = request_workspace()
    if workspace_id is not None:
        AuditService(db).add(workspace_id, None, action, resource_type="model",
                             resource_name=now.model_id if now is not None else None, details={"provider": provider})
    return now


def set_suggested(db: Session, provider: str, model_id: str) -> LLMModel:
    """Make ``model_id`` the provider's suggested model, unmarking the one before, in one transaction.

    The model must be an active row of the install on that provider. Refused under an install lock, where
    the lock's default model is the suggested one. Returns the marked row."""
    slug = provider_slug(provider)
    _refuse_under_a_lock()
    row = active_install_row(db, slug, model_id)
    if row is None:
        raise SuggestedModelRefused(NOT_ACTIVE_SENTENCE.format(model_id=model_id, provider=slug), NOT_ACTIVE)
    _in_one_transaction(db, slug, lambda: _recorded(db, "model:suggested_set", slug, mark_suggested(db, row) or row))
    logger.info("The suggested model for %s is now %s", slug, row.model_id)
    return row


def _back_to_release(db: Session, slug: str) -> Optional[LLMModel]:
    """Unmark the provider's suggested row, then mark this release's name for it when its row is an active
    row of the install. Returns the row now suggested, or None. Flushes, commits nothing."""
    clear_suggested(db, slug)
    model_id = release_model_id(slug)
    row = active_install_row(db, slug, model_id) if model_id is not None else None
    if row is not None:
        mark_suggested(db, row)
    return row


def clear_provider_suggested(db: Session, provider: str) -> Optional[LLMModel]:
    """Put the provider back on this release's suggestion, in one transaction: the admin's choice is
    unmarked, and the model the release names for the provider is marked when its row is active. Returns the
    row now suggested, or None when the release names none or its row is not in the catalogue. A refresh
    would apply the same name by the same rule, so it never undoes a clear later. Refused under an install
    lock."""
    slug = provider_slug(provider)
    _refuse_under_a_lock()
    current = suggested_row(db, slug)
    was = current.model_id if current is not None else None
    now = _in_one_transaction(db, slug, lambda: _recorded(db, "model:suggested_cleared", slug, _back_to_release(db, slug)))
    logger.info("The suggested model for %s was cleared (was %s, now the release's %s)", slug, was,
                now.model_id if now is not None else None)
    return now


__all__ = [
    "ACTIVE", "CHANGED_MEANWHILE", "FAILED", "KEPT", "LOCKED", "NOTHING_REFRESHED", "NOT_ACTIVE",
    "NOT_IN_CATALOGUE", "NOT_NAMED", "RELEASE_SUGGESTED_MODELS", "SET", "SuggestedModelRefused",
    "UNKNOWN_PROVIDER", "active_install_row", "apply_release_suggestion", "clear_provider_suggested",
    "clear_suggested", "keep_in_step_with_lock", "mark_suggested", "provider_slug", "release_model_id",
    "seed_one", "set_suggested", "suggest_after_refresh", "suggested_row",
]
