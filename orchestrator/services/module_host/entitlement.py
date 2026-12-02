"""The one question: may this workspace use this module? (PRD-288 §9.5, US-101, D18.)

``may_use(db, workspace_id, manifest)`` answers ``Answer(allowed, read_only, reason)``. Asked in
this order, the first that answers wins:

1. **A provider registered at start-up** (none in open core). An enterprise install registers its
   own, as sign-in methods are registered (``core/auth/sign_in_methods.py``). One provider at most:
   a second registration is ``AlreadyRegistered``. Registration closes when start-up ends
   (``close_registration``, called by ``core/auth/sign_in_start_up.py``) or at the first question,
   whichever is first; after that it is ``RegistrationClosed``. A provider that fails, or answers
   anything but an ``Answer``, is a refusal with a reason, logged.
2. **The hosted edition's plan** (the ``module_entitlement`` capability is ``plan``): a plan with a
   ``modules`` list (``services/plan_tiers.plan_modules``) allows exactly the ids in it and no other;
   an empty list allows none. Only a plan with no list gives core's default.
3. **Core's default.** A module made only of data parts is allowed. Any other is not, and the reason
   says so.

The edition is read only through its capability (``core.editions``), never compared.

A request that asks about every module (the menu, the module list) reads the workspace's plan once,
with ``plan_listing``, and hands it to ``may_use`` for each module; asked alone, ``may_use`` reads it
itself. The plan comes from the workspace's row through the session (``db.get``), so a request that
has already loaded that row (the menu does) sends no second query for it.
"""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import Any, Callable, FrozenSet, Optional, Tuple

from sqlalchemy.orm import Session

from core import editions
from core.auth.sign_in_methods import AlreadyRegistered, RegistrationClosed
from services.module_host.manifest import Manifest

logger = logging.getLogger(__name__)

DEFAULT_REFUSED = ("This module has a service or built-in code, and this install allows only modules made of "
                   "data parts. Ask whoever runs it.")
PLAN_REFUSED = "This workspace's plan does not include this module."
PROVIDER_FAILED = "Whether this workspace may use this module could not be checked. Try again later."
NOT_ALLOWED = "This workspace may not use this module."


@dataclass(frozen=True)
class Answer:
    """The answer to the one question: allowed, read-only (reads work, writes stop), and why not."""

    allowed: bool
    read_only: bool = False
    reason: Optional[str] = None


ModuleProvider = Callable[[Session, Any, Manifest], Answer]


class ProviderRegistry:
    """The one provider that answers the question; closed for registration once start-up ends."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._registered: Optional[Tuple[str, ModuleProvider]] = None
        self._closed = False

    def register_provider(self, name: str, provider: ModuleProvider) -> None:
        """Make ``provider`` the one answer, before start-up ends. A second one is an error."""
        with self._lock:
            if self._closed:
                raise RegistrationClosed(f"module provider registration closed at start-up; {name!r} came too late")
            if self._registered is not None:
                raise AlreadyRegistered(f"a module provider is already registered ({self._registered[0]!r}); "
                                        f"{name!r} cannot be a second")
            self._registered = (name, provider)

    def close(self) -> None:
        """Refuse every registration from now on (idempotent)."""
        with self._lock:
            self._closed = True

    @property
    def closed(self) -> bool:
        """Whether registration has closed."""
        return self._closed

    def provider(self) -> Optional[ModuleProvider]:
        """The registered provider, or None. The question has been asked, so registration closes."""
        self.close()
        return self._registered[1] if self._registered else None


REGISTRY = ProviderRegistry()


def register_provider(name: str, provider: ModuleProvider) -> None:
    """Register the install's one module provider (``ProviderRegistry.register_provider``)."""
    REGISTRY.register_provider(name, provider)


def close_registration() -> None:
    """Close module provider registration: start-up has ended."""
    REGISTRY.close()


def default_answer(manifest: Manifest) -> Answer:
    """Core's own answer: a module made only of data parts is allowed; any other is not."""
    if manifest.data_only:
        return Answer(allowed=True)
    return Answer(allowed=False, reason=DEFAULT_REFUSED)


@dataclass(frozen=True)
class PlanListing:
    """A workspace plan's module ids, read once for a request that asks about many modules; ``ids`` is
    None when the plan has no list, and core's default answers (an empty list allows no module)."""

    ids: Optional[FrozenSet[str]]


def plan_listing(db: Session, workspace_id: Any) -> Optional[PlanListing]:
    """The workspace plan's module ids when the plan answers on this install (the hosted edition, and no
    provider registered); None, reading nothing, when it does not."""
    if REGISTRY.provider() is not None:
        return None
    if editions.current().module_entitlement != editions.MODULE_ENTITLEMENT_PLAN:
        return None
    listed = _plan_modules(db, workspace_id)
    return PlanListing(ids=None if listed is None else frozenset(listed))


def may_use(db: Session, workspace_id: Any, manifest: Manifest, listing: Optional[PlanListing] = None) -> Answer:
    """May ``workspace_id`` use the module ``manifest`` describes? The provider, the plan, or the default.
    ``listing`` is the plan's module ids read once for the request (``plan_listing``); read here when None."""
    provider = REGISTRY.provider()
    if provider is not None:
        return _asked(provider, db, workspace_id, manifest)
    if editions.current().module_entitlement == editions.MODULE_ENTITLEMENT_PLAN:
        plan = listing if listing is not None else plan_listing(db, workspace_id)
        if plan is not None and plan.ids is not None:
            return Answer(allowed=True) if manifest.id in plan.ids else Answer(allowed=False, reason=PLAN_REFUSED)
    return default_answer(manifest)


def _asked(provider: ModuleProvider, db: Session, workspace_id: Any, manifest: Manifest) -> Answer:
    try:
        answer = provider(db, workspace_id, manifest)
    except Exception:
        logger.exception("[module-host] the module provider failed for %s in workspace %s", manifest.id, workspace_id)
        return Answer(allowed=False, reason=PROVIDER_FAILED)
    if not isinstance(answer, Answer):
        logger.error("[module-host] the module provider answered %r for %s; read as a refusal", answer, manifest.id)
        return Answer(allowed=False, reason=PROVIDER_FAILED)
    if not answer.allowed and not answer.reason:
        return Answer(allowed=False, read_only=answer.read_only, reason=NOT_ALLOWED)
    return answer


def _plan_modules(db: Session, workspace_id: Any) -> Optional[Tuple[str, ...]]:
    from core.models.workspaces import Workspace
    from services.plan_tiers import plan_modules

    workspace = db.get(Workspace, workspace_id)
    return plan_modules(workspace.plan if workspace is not None else None)


__all__ = [
    "DEFAULT_REFUSED", "NOT_ALLOWED", "PLAN_REFUSED", "PROVIDER_FAILED", "REGISTRY", "Answer", "ModuleProvider",
    "PlanListing", "ProviderRegistry", "close_registration", "default_answer", "may_use", "plan_listing",
    "register_provider",
]
