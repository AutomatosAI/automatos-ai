"""A module's three states for one workspace, and the one word the Modules screen shows (PRD-288 §4.4, §9.3).

* **Present**, the operator's: the install has every part (``presence.presence_of``).
* **Allowed**, the contract's: the answer to the one question (``entitlement.may_use``), with
  ``read_only`` when the answer says reads still work and writes stop, and, while it allows, ``basis``:
  why (a provider, the plan, the operator's list, or data parts only; ``entitlement.BASES``, PRD-290 §5.1).
* **On**, a workspace manager's: the workspace's ``workspace_modules`` row says so.

``state`` is one of ``not_allowed``, ``not_present``, ``read_only``, ``off`` and ``on``, tried in
that order: a module that is not allowed says so before it says it is missing, and read-only comes
before off and on. Every state that is false carries a sentence for a person.

A part whose ``needs`` names an optional module the install does not have (known and present) is
left out; ``left_out`` pairs each such part with the module it waits for.

``reviewed`` is true only while the key that signed the package is still trusted, asked on every read
(``signer.py``); a module in a reserved namespace whose key no longer counts is not present, with
``signer.UNTRUSTED_SIGNER`` as the reason, so it is hidden and its key is refused.

What every module's state needs from the database is read once for a list (``states_for_workspace``):
the packages (their file texts left unloaded), the workspace's rows, the plan (``entitlement.plan_listing``,
hosted edition) and the signing keys still trusted (only when a package is signed). Each manifest is
parsed once per process until it changes (``manifest_cache``).

Every read is scoped to the workspace asked about; ``module_packages`` is install-wide.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Tuple

from sqlalchemy.orm import Session

from config import config
from core.models.module_host import ModulePackage, WorkspaceModule
from services.module_host.core_version import CoreVersion, core_satisfies
from services.module_host.entitlement import PlanListing, may_use, plan_listing
from services.module_host.errors import ManifestRefused
from services.module_host.manifest import Manifest, Part
from services.module_host.needs import left_out_parts
from services.module_host.ids import is_module_id
from services.module_host.packages import known_packages, manifest_of, package_of
from services.module_host.presence import Presence, presence_of
from services.module_host.signer import UNTRUSTED_SIGNER, is_reviewed, needs_a_trusted_signer, trusted_signers

logger = logging.getLogger(__name__)

NOT_ALLOWED = "not_allowed"
NOT_PRESENT = "not_present"
READ_ONLY = "read_only"
OFF = "off"
ON = "on"
STATE_WORDS = (NOT_ALLOWED, NOT_PRESENT, READ_ONLY, OFF, ON)

NEVER_SWITCHED_ON = "No one has switched it on in this workspace."
SWITCHED_OFF = "A workspace manager switched it off in this workspace."
NOT_ALLOWED_REASON = "This workspace may not use this module."
READ_ONLY_REASON = "This workspace may read this module's work now, and not add to it."


@dataclass(frozen=True)
class Flag:
    """One state: its value, and the sentence that says why when it is false."""

    value: bool
    reason: Optional[str] = None

    def as_dict(self) -> Dict[str, Any]:
        """``{"value", "reason"}``, as a module's row carries it."""
        return {"value": self.value, "reason": self.reason}


@dataclass(frozen=True)
class AllowedFlag(Flag):
    """The allowed state, which also says why while it is true (``entitlement.BASES``); None while false."""

    basis: Optional[str] = None

    def as_dict(self) -> Dict[str, Any]:
        """``{"value", "reason", "basis"}``, as a module's row carries it."""
        return {**super().as_dict(), "basis": self.basis}


@dataclass(frozen=True)
class ModuleState:
    """A module as one workspace sees it: its package and manifest, its states and what is left out."""

    workspace_id: Any
    package: ModulePackage
    manifest: Manifest
    choice: Optional[WorkspaceModule]
    present: Flag
    allowed: AllowedFlag
    on: Flag
    read_only: bool
    state: str
    core_version: CoreVersion
    left_out: Tuple[Tuple[Part, str], ...] = ()
    read_only_reason: Optional[str] = None  # why writes stop, while ``read_only``
    reviewed: bool = False  # the key that signed the package is still trusted

    @property
    def module_id(self) -> str:
        """The module's id, ``<namespace>.<slug>``."""
        return self.package.module_id


def state_word(present: bool, allowed: bool, on: bool, read_only: bool) -> str:
    """The one word for these states: not allowed, then not present, then read-only, then off or on."""
    if not allowed:
        return NOT_ALLOWED
    if not present:
        return NOT_PRESENT
    if read_only:
        return READ_ONLY
    return ON if on else OFF


@dataclass(frozen=True)
class _Known:
    """What every module's state reads once: the present module ids, the signing keys still trusted, and the
    plan's module ids (None: ``may_use`` reads them itself, or the plan does not answer here)."""

    present_ids: FrozenSet[str]
    trusted: FrozenSet[str]
    listing: Optional[PlanListing] = None


def state_of(db: Session, workspace_id: Any, package: ModulePackage) -> Optional[ModuleState]:
    """``package``'s module for ``workspace_id``; None when its stored manifest no longer reads."""
    manifest = _readable(package)
    if manifest is None:
        return None
    choice = db.get(WorkspaceModule, (workspace_id, package.module_id))
    optional = _readable_among(db, manifest.optional_needs)
    trusted = trusted_signers(db, (package, *(other for other, _ in optional)))
    known = _Known(present_ids=_present_ids(optional, trusted), trusted=trusted)
    return _state(db, workspace_id, package, manifest, choice, known)


def state_for(db: Session, workspace_id: Any, module_id: Any) -> Optional[ModuleState]:
    """The module ``module_id`` for ``workspace_id``; None when it is no module id, or the install holds no readable
    package for it. The id is checked before anything is read."""
    package = package_of(db, module_id) if is_module_id(module_id) else None
    return state_of(db, workspace_id, package) if package is not None else None


def states_for_workspace(db: Session, workspace_id: Any) -> Tuple[ModuleState, ...]:
    """Every module the install knows, for ``workspace_id``, by id. One that no longer reads is skipped."""
    readable = [(package, manifest) for package in known_packages(db)
                for manifest in (_readable(package),) if manifest is not None]
    choices = {row.module_id: row for row in
               db.query(WorkspaceModule).filter(WorkspaceModule.workspace_id == workspace_id).all()}
    trusted = trusted_signers(db, (package for package, _ in readable))
    listing = plan_listing(db, workspace_id) if readable else None
    known = _Known(present_ids=_present_ids(readable, trusted), trusted=trusted, listing=listing)
    return tuple(_state(db, workspace_id, package, manifest, choices.get(package.module_id), known)
                 for package, manifest in readable)


def presence(package: ModulePackage, manifest: Manifest, trusted: FrozenSet[str]) -> Presence:
    """Whether the install has the module: a reserved namespace's module also needs its signing key to count."""
    if needs_a_trusted_signer(manifest) and not is_reviewed(package, trusted):
        return Presence(False, UNTRUSTED_SIGNER)
    return presence_of(package, manifest)


def _state(db: Session, workspace_id: Any, package: ModulePackage, manifest: Manifest,
           choice: Optional[WorkspaceModule], known: _Known) -> ModuleState:
    present_now = presence(package, manifest, known.trusted)
    answer = may_use(db, workspace_id, manifest, known.listing)
    present = Flag(present_now.value, present_now.reason)
    allowed = AllowedFlag(answer.allowed, None if answer.allowed else (answer.reason or NOT_ALLOWED_REASON),
                          basis=answer.basis if answer.allowed else None)
    on = _on(choice)
    read_only = bool(answer.allowed and answer.read_only)
    return ModuleState(
        workspace_id=workspace_id, package=package, manifest=manifest, choice=choice,
        present=present, allowed=allowed, on=on, read_only=read_only,
        state=state_word(present.value, allowed.value, on.value, read_only),
        core_version=core_satisfies(manifest.core_range, config.AUTOMATOS_VERSION),
        left_out=tuple(left_out_parts(manifest, known.present_ids)),
        read_only_reason=(answer.reason or READ_ONLY_REASON) if read_only else None,
        reviewed=is_reviewed(package, known.trusted),
    )


def _on(choice: Optional[WorkspaceModule]) -> Flag:
    if choice is not None and choice.is_on:
        return Flag(True)
    if choice is not None and choice.switched_off_at is not None:
        return Flag(False, SWITCHED_OFF)
    return Flag(False, NEVER_SWITCHED_ON)


def _readable_among(db: Session, module_ids: Iterable[str]) -> List[Tuple[ModulePackage, Manifest]]:
    """The packages of ``module_ids`` the install holds whose manifests read, each with its manifest."""
    wanted = tuple(module_ids)
    if not wanted:
        return []
    packages = db.query(ModulePackage).filter(ModulePackage.module_id.in_(wanted)).all()
    return [(package, manifest) for package in packages
            for manifest in (_readable(package),) if manifest is not None]


def _present_ids(readable: Iterable[Tuple[ModulePackage, Manifest]], trusted: FrozenSet[str]) -> FrozenSet[str]:
    """The ids of the modules among ``readable`` the install has: known and present."""
    return frozenset(package.module_id for package, manifest in readable
                     if presence(package, manifest, trusted).value)


def _readable(package: ModulePackage) -> Optional[Manifest]:
    try:
        return manifest_of(package)
    except ManifestRefused as refused:
        logger.warning("[module-host] the stored manifest of %s no longer reads (%s); it is not listed",
                       package.module_id, refused.code)
        return None


__all__ = [
    "NEVER_SWITCHED_ON", "NOT_ALLOWED", "NOT_ALLOWED_REASON", "NOT_PRESENT", "OFF", "ON", "READ_ONLY", "READ_ONLY_REASON",
    "STATE_WORDS", "SWITCHED_OFF", "AllowedFlag", "Flag", "ModuleState", "presence", "state_for", "state_of", "state_word",
    "states_for_workspace",
]
