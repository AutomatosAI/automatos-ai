"""A module's three states for one workspace, and the one word the Modules screen shows (PRD-288 §4.4, §9.3).

* **Present**, the operator's: the install has every part (``presence.presence_of``).
* **Allowed**, the contract's: the answer to the one question (``entitlement.may_use``), with
  ``read_only`` when the answer says reads still work and writes stop.
* **On**, a workspace manager's: the workspace's ``workspace_modules`` row says so.

``state`` is one of ``not_allowed``, ``not_present``, ``read_only``, ``off`` and ``on``, tried in
that order: a module that is not allowed says so before it says it is missing, and read-only comes
before off and on. Every state that is false carries a sentence for a person.

A part whose ``needs`` names an optional module the install does not have (known and present) is
left out; ``left_out`` pairs each such part with the module it waits for.

Every read is scoped to the workspace asked about; ``module_packages`` is install-wide.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, Iterable, Optional, Tuple

from sqlalchemy.orm import Session

from config import config
from core.models.module_host import ModulePackage, WorkspaceModule
from services.module_host.core_version import CoreVersion, core_satisfies
from services.module_host.entitlement import may_use
from services.module_host.errors import ManifestRefused
from services.module_host.manifest import Manifest, Part
from services.module_host.needs import left_out_parts
from services.module_host.packages import known_packages, manifest_of
from services.module_host.presence import presence_of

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
class ModuleState:
    """A module as one workspace sees it: its package and manifest, its states and what is left out."""

    workspace_id: Any
    package: ModulePackage
    manifest: Manifest
    choice: Optional[WorkspaceModule]
    present: Flag
    allowed: Flag
    on: Flag
    read_only: bool
    state: str
    core_version: CoreVersion
    left_out: Tuple[Tuple[Part, str], ...] = ()
    read_only_reason: Optional[str] = None  # why writes stop, while ``read_only``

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


def state_of(db: Session, workspace_id: Any, package: ModulePackage) -> Optional[ModuleState]:
    """``package``'s module for ``workspace_id``; None when its stored manifest no longer reads."""
    manifest = _readable(package)
    if manifest is None:
        return None
    choice = db.get(WorkspaceModule, (workspace_id, package.module_id))
    return _state(db, workspace_id, package, manifest, choice, _present_among(db, manifest.optional_needs))


def states_for_workspace(db: Session, workspace_id: Any) -> Tuple[ModuleState, ...]:
    """Every module the install knows, for ``workspace_id``, by id. One that no longer reads is skipped."""
    readable = [(package, manifest) for package in known_packages(db)
                for manifest in (_readable(package),) if manifest is not None]
    choices = {row.module_id: row for row in
               db.query(WorkspaceModule).filter(WorkspaceModule.workspace_id == workspace_id).all()}
    present = frozenset(package.module_id for package, manifest in readable
                        if presence_of(package, manifest).value)
    return tuple(_state(db, workspace_id, package, manifest, choices.get(package.module_id), present)
                 for package, manifest in readable)


def _state(db: Session, workspace_id: Any, package: ModulePackage, manifest: Manifest,
           choice: Optional[WorkspaceModule], present_ids: FrozenSet[str]) -> ModuleState:
    presence = presence_of(package, manifest)
    answer = may_use(db, workspace_id, manifest)
    present = Flag(presence.value, presence.reason)
    allowed = Flag(answer.allowed, None if answer.allowed else (answer.reason or NOT_ALLOWED_REASON))
    on = _on(choice)
    read_only = bool(answer.allowed and answer.read_only)
    return ModuleState(
        workspace_id=workspace_id, package=package, manifest=manifest, choice=choice,
        present=present, allowed=allowed, on=on, read_only=read_only,
        state=state_word(present.value, allowed.value, on.value, read_only),
        core_version=core_satisfies(manifest.core_range, config.AUTOMATOS_VERSION),
        left_out=tuple(left_out_parts(manifest, present_ids)),
        read_only_reason=(answer.reason or READ_ONLY_REASON) if read_only else None,
    )


def _on(choice: Optional[WorkspaceModule]) -> Flag:
    if choice is not None and choice.is_on:
        return Flag(True)
    if choice is not None and choice.switched_off_at is not None:
        return Flag(False, SWITCHED_OFF)
    return Flag(False, NEVER_SWITCHED_ON)


def _present_among(db: Session, module_ids: Iterable[str]) -> FrozenSet[str]:
    """Which of ``module_ids`` the install has: known and present."""
    wanted = tuple(module_ids)
    if not wanted:
        return frozenset()
    packages = db.query(ModulePackage).filter(ModulePackage.module_id.in_(wanted)).all()
    return frozenset(package.module_id for package in packages
                     for manifest in (_readable(package),) if manifest is not None
                     and presence_of(package, manifest).value)


def _readable(package: ModulePackage) -> Optional[Manifest]:
    try:
        return manifest_of(package)
    except ManifestRefused as refused:
        logger.warning("[module-host] the stored manifest of %s no longer reads (%s); it is not listed",
                       package.module_id, refused.code)
        return None


__all__ = [
    "NEVER_SWITCHED_ON", "NOT_ALLOWED", "NOT_ALLOWED_REASON", "NOT_PRESENT", "OFF", "ON", "READ_ONLY", "READ_ONLY_REASON",
    "STATE_WORDS", "SWITCHED_OFF", "Flag", "ModuleState", "state_of", "state_word", "states_for_workspace",
]
