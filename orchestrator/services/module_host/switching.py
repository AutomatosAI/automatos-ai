"""A workspace manager switches a module on or off in their workspace (PRD-288 §4.4, §4.5, §9.3; US-103, US-104).

**On** (``switch_on``), in one transaction: it first locks the module's package row ``FOR SHARE`` and
reads it again (``packages.locked_package``), so it works from the package as it is now and a removal or
a replacement of the package waits for it, or it for them; a package gone by then is ``PackageGone``
(the route's 404). Then it locks the workspace's row for the module (``locked_choice``: ``SELECT … FOR
UPDATE``, the row made first when there is none), so two requests can never both mint a key. Lock
order: the package row, then the workspace's row, then the rows of the modules it needs:

* already on: nothing changes and no key is minted;
* refused with the reason, changing nothing, when the module is not allowed, not present or read-only,
  when the scopes the person was shown are not exactly the manifest's (it says to look again), or when
  a module it hard-needs is not on in this workspace (naming both). The needed modules' rows are locked
  while it checks, so a concurrent ``switch_off`` of one cannot leave this module on and it off;
* refused with the plan's sentence, changing nothing, when the agents the module brings would take the workspace
  past its plan's agents (PRD-290 D3);
* refused, changing nothing, when a stored document of what it brings no longer reads (naming the file), or when
  writing what it brings fails (a plain sentence; the cause is logged);
* otherwise what the module brings comes into the workspace (PRD-290 §5.2, ``bring_in``: its agents, Playbooks and
  skills, and its paused copies resumed), the row is marked on, the module's key is minted when its manifest lists
  scopes (``module_keys.add_module_key``) and an audit row is written, naming what was added. All of it commits
  together.

**Off** (``switch_off``), under the same lock: already off changes nothing; refused, naming both, while a
module that hard-needs it is on in this workspace; otherwise the row is marked off, every active key of
the module in this workspace is revoked, the module's agents in this workspace are paused (PRD-290 D4,
``module_paused.pause_copies``), its skills there are turned off (``module_skills_off.disable_skills``; switching
on turns on again only those), and an audit row is written, together. Nothing else is
deleted: the row stays, and so do the tickets the key filed and the audit rows it left.

**Off with no package** (``switch_off_without_package``): when the install holds no readable package for
the id and the workspace has a row, the row is switched off, every active key of the module in the
workspace is revoked, its agents there are paused and its skills there turned off, under the same lock, with an
audit row. So a key is never left that no one can
revoke. With no row it changes nothing and says so.

Every read and write is scoped to the actor's workspace.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Optional, Sequence

from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from core.models.module_host import ModulePackage, WorkspaceModule
from services.agent_quota import AgentLimitReached
from services.marketplace_bundles.errors import BundleError
from services.marketplace_bundles.module_items import SourceRefused
from services.module_host.bring_in import BroughtIn, bring_in
from services.module_host.brings_store import stored_brought
from services.module_host.errors import ManifestRefused
from services.module_host.manifest import Manifest
from services.module_host.module_keys import MintedKey, add_module_key, revoke_module_keys
from services.module_host.module_paused import pause_copies
from services.module_host.module_skills_off import disable_skills
from services.module_host.module_workflows import bring_workflows
from services.module_host.packages import Actor, audit_row, locked_package, manifest_of
from services.module_host.partner_packs import disable_module_partner_packs, enable_module_partner_packs
from services.module_host.states import ModuleState, state_of
from services.package_installer import PackageInstallError

logger = logging.getLogger(__name__)

SWITCHED_ON = "module:switched_on"
SWITCHED_OFF = "module:switched_off"

SCOPES_CHANGED = ("The scopes of {module} have changed since they were shown to you. Look at them again, "
                  "then switch it on.")
CANNOT_SWITCH_ON = "{module} can't be switched on. {reason}"
READ_ONLY_NOW = "{module} is read-only in this workspace, so it can't be switched on. {reason}"
NEED_NOT_ON = "{module} needs the module {need}, which is not on in this workspace. Switch {need} on first."
NEEDED_BY = "{needed_by} needs {module}, and it is on in this workspace. Switch {needed_by} off first."
UNREADABLE = "The stored manifest of {module} no longer reads, so it can't be switched on."
CANNOT_BRING = "{module} can't be switched on: one of its documents can't be added here. {reason}"
NOT_BROUGHT = ("{module} can't be switched on: what it brings could not be added to this workspace, so nothing was "
               "changed. Try again in a moment; if it happens again, ask whoever added the module to check it.")


GONE = "This install no longer holds {module}."


class PackageGone(Exception):
    """The install no longer holds the module's package; nothing was changed. The route answers 404."""


class SwitchRefused(Exception):
    """A switch the host refuses; ``message`` is one sentence for a person. Nothing was changed."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


@dataclass(frozen=True)
class SwitchedOn:
    """The module's state after switching it on, and the key minted for it (None when none was)."""

    state: ModuleState
    key: Optional[MintedKey]


def _now() -> datetime:
    return datetime.now(timezone.utc)


def locked_choice(db: Session, workspace_id: Any, module_id: str, *, create: bool) -> Optional[WorkspaceModule]:
    """The workspace's row for the module, locked ``FOR UPDATE`` until the transaction ends; made first
    when ``create`` and there is none (two requests that race make it once). None when absent."""
    if create:
        db.execute(pg_insert(WorkspaceModule.__table__)
                   .values(workspace_id=workspace_id, module_id=module_id)
                   .on_conflict_do_nothing(index_elements=["workspace_id", "module_id"]))
    return (db.query(WorkspaceModule)
            .filter(WorkspaceModule.workspace_id == workspace_id, WorkspaceModule.module_id == module_id)
            .with_for_update().populate_existing().first())


def switch_on(db: Session, actor: Actor, package: ModulePackage, shown_scopes: Sequence[str]) -> SwitchedOn:
    """Switch the module on in the actor's workspace and mint its key (module docstring), from its package
    as it is under the lock. ``SwitchRefused`` when it may not be, ``PackageGone`` when the install no longer
    holds it; nothing is changed then."""
    workspace_id, module_id = actor.workspace_id, package.module_id
    # Lock order: the package row (FOR SHARE), then the workspace's row, then the needed modules' rows.
    current = locked_package(db, module_id, share=True)
    if current is None:
        db.rollback()
        raise PackageGone(GONE.format(module=module_id))
    choice = locked_choice(db, workspace_id, module_id, create=True)
    if choice.is_on:
        db.commit()  # nothing changed; this ends the transaction and its locks
        return SwitchedOn(state=_fresh_state(db, workspace_id, current), key=None)
    state = state_of(db, workspace_id, current)
    refusal = UNREADABLE.format(module=module_id) if state is None else _on_refusal(db, state, shown_scopes)
    if refusal is not None:
        db.rollback()
        raise SwitchRefused(refusal)
    brought_in = _bring_in_or_refuse(db, actor, current, state.manifest)
    try:
        packs_on = enable_module_partner_packs(db, workspace_id, current, state.manifest)
        choice.is_on, choice.switched_on_at, choice.switched_on_by = True, _now(), actor.user_id
        db.flush()  # a module's connectors are offered while it is on, and its workflows may use them
        workflows = bring_workflows(db, workspace_id, current, state.manifest, actor.user_id)
    except ManifestRefused as exc:
        db.rollback()
        raise SwitchRefused(exc.message) from None
    key = add_module_key(db, workspace_id, state.manifest)
    details = {"version": current.version, "scopes": list(state.manifest.scopes), "key_id": key.id if key else None,
               "partner_packs_enabled": packs_on, "workflows": workflows, **brought_in.as_details()}
    db.add(audit_row(actor, SWITCHED_ON, module_id, details, name=state.manifest.name))
    db.commit()
    return SwitchedOn(state=_fresh_state(db, workspace_id, current), key=key)


def switch_off(db: Session, actor: Actor, package: ModulePackage) -> ModuleState:
    """Switch the module off in the actor's workspace and revoke its keys (module docstring).
    ``SwitchRefused`` while a module that needs it is on; nothing is changed then."""
    workspace_id, module_id = actor.workspace_id, package.module_id
    choice = locked_choice(db, workspace_id, module_id, create=False)
    if choice is None or not choice.is_on:
        db.commit()  # nothing changed; this ends the transaction and its lock
        return _fresh_state(db, workspace_id, package)
    needed_by = _on_and_needing(db, workspace_id, module_id)
    if needed_by is not None:
        db.rollback()
        raise SwitchRefused(NEEDED_BY.format(needed_by=needed_by, module=module_id))
    revoked = revoke_module_keys(db, workspace_id, module_id)
    paused = pause_copies(db, module_id, workspace_id)
    skills_off = disable_skills(db, module_id, workspace_id)
    packs_off = disable_module_partner_packs(db, workspace_id, module_id)
    choice.is_on, choice.switched_off_at = False, _now()
    db.add(audit_row(actor, SWITCHED_OFF, module_id, {"version": package.version, "keys_revoked": revoked,
                                                      "agents_paused": paused, "skills_disabled": skills_off,
                                                      "partner_packs_disabled": packs_off}))
    db.commit()
    return _fresh_state(db, workspace_id, package)


def switch_off_without_package(db: Session, actor: Actor, module_id: str) -> bool:
    """Switch off, and revoke the keys of, a module the install holds no readable package for (module
    docstring). False, changing nothing, when the actor's workspace has no row for it."""
    workspace_id = actor.workspace_id
    choice = locked_choice(db, workspace_id, module_id, create=False)
    if choice is None:
        db.commit()  # nothing changed; this ends the transaction
        return False
    was_on = choice.is_on
    revoked = revoke_module_keys(db, workspace_id, module_id)
    paused = pause_copies(db, module_id, workspace_id)
    skills_off = disable_skills(db, module_id, workspace_id)
    packs_off = disable_module_partner_packs(db, workspace_id, module_id)
    if was_on:
        choice.is_on, choice.switched_off_at = False, _now()
    if was_on or revoked or paused or skills_off or packs_off:
        db.add(audit_row(actor, SWITCHED_OFF, module_id, {"version": None, "keys_revoked": revoked,
                                                          "agents_paused": paused, "skills_disabled": skills_off,
                                                          "partner_packs_disabled": packs_off}))
    db.commit()
    return True


def _bring_in_or_refuse(db: Session, actor: Actor, package: ModulePackage, manifest: Manifest) -> BroughtIn:
    """What the module brings, brought into the actor's workspace in this transaction (``bring_in``). Past the
    plan's agents, a stored document that no longer reads, or a document that can't be written, it rolls back and
    is ``SwitchRefused``: nothing changed. A failure the installer or the database raises while writing (a row that
    clashes, a reference it can't resolve, a document its check refuses) is logged with its cause and refused in a
    plain sentence (``NOT_BROUGHT``)."""
    module_id = package.module_id
    try:
        return bring_in(db, actor.workspace_id, actor.user_id, module_id, stored_brought(db, package, manifest))
    except AgentLimitReached as limit:
        db.rollback()
        raise SwitchRefused(limit.refusal["message"]) from None
    except (SourceRefused, ManifestRefused) as refused:
        db.rollback()
        raise SwitchRefused(CANNOT_BRING.format(module=module_id, reason=refused.message)) from None
    except (IntegrityError, PackageInstallError, BundleError, ValueError):
        db.rollback()
        logger.exception("[module-host] bringing %s into workspace %s failed", module_id, actor.workspace_id)
        raise SwitchRefused(NOT_BROUGHT.format(module=module_id)) from None


def _on_refusal(db: Session, state: ModuleState, shown_scopes: Sequence[str]) -> Optional[str]:
    """Why the module may not be switched on now, or None."""
    module_id = state.module_id
    if not state.allowed.value:
        return CANNOT_SWITCH_ON.format(module=module_id, reason=state.allowed.reason)
    if not state.present.value:
        return CANNOT_SWITCH_ON.format(module=module_id, reason=state.present.reason)
    if state.read_only:
        return READ_ONLY_NOW.format(module=module_id, reason=state.read_only_reason)
    if sorted(shown_scopes) != sorted(state.manifest.scopes):
        return SCOPES_CHANGED.format(module=module_id)
    need = _first_need_not_on(db, state.workspace_id, state.manifest)
    return NEED_NOT_ON.format(module=module_id, need=need) if need is not None else None


def _first_need_not_on(db: Session, workspace_id: Any, manifest: Manifest) -> Optional[str]:
    """The first module ``manifest`` hard-needs that is not on in the workspace, or None.

    The needed modules' rows are locked ``FOR UPDATE`` until the switch commits, in module id order, so a
    ``switch_off`` of one of them waits for it, and then finds this module on and refuses. Lock order:
    the package row, then this module's row (``switch_on``), then these. ``switch_off`` locks only its
    own row and reads the others without a lock, so it never waits for a lock this switch holds while
    holding one this switch waits for: no deadlock between them."""
    if not manifest.hard_needs:
        return None
    rows = (db.query(WorkspaceModule)
            .filter(WorkspaceModule.workspace_id == workspace_id, WorkspaceModule.module_id.in_(manifest.hard_needs))
            .order_by(WorkspaceModule.module_id).with_for_update().populate_existing().all())
    on = {row.module_id for row in rows if row.is_on}
    return next((need for need in manifest.hard_needs if need not in on), None)


def _on_and_needing(db: Session, workspace_id: Any, module_id: str) -> Optional[str]:
    """A module on in the workspace that hard-needs ``module_id``, or None."""
    on_ids = [other for (other,) in db.query(WorkspaceModule.module_id).filter(
        WorkspaceModule.workspace_id == workspace_id, WorkspaceModule.is_on.is_(True),
        WorkspaceModule.module_id != module_id)]
    if not on_ids:
        return None
    packages = db.query(ModulePackage).filter(ModulePackage.module_id.in_(on_ids)).order_by(ModulePackage.module_id)
    return next((package.module_id for package in packages if module_id in _hard_needs(package)), None)


def _hard_needs(package: ModulePackage) -> Sequence[str]:
    """The package's hard needs; none when its stored manifest no longer reads."""
    try:
        return manifest_of(package).hard_needs
    except ManifestRefused:
        return ()


def _fresh_state(db: Session, workspace_id: Any, package: ModulePackage) -> ModuleState:
    """The module's state read again, as it now stands."""
    db.expire_all()
    state = state_of(db, workspace_id, db.get(ModulePackage, package.module_id) or package)
    if state is None:
        raise SwitchRefused(UNREADABLE.format(module=package.module_id))
    return state


__all__ = [
    "CANNOT_BRING", "GONE", "NOT_BROUGHT", "SWITCHED_OFF", "SWITCHED_ON", "PackageGone", "SwitchRefused", "SwitchedOn", "locked_choice", "switch_off",
    "switch_off_without_package", "switch_on",
]
