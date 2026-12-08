"""The operator's side of the module host: adding and removing a module's package (PRD-288 D24, §9.2).

A package is a module's manifest and the text of the files it lists. ``add_package`` checks it in
this order, and stores nothing until every check has passed:

1. the manifest (``parse_manifest``: its shape and the naming rule);
2. the path's id is the manifest's own;
3. the core version (``check_core_version``): refused only when this build's version is known and
   too old (D14);
4. the hard needs (``check_hard_needs``): every module it needs is one the install already knows,
   and the refusal names both modules;
5. the files given (``check_files``). None given is allowed: the module is then known and not
   present, so a workspace can ask for it. When every listed file is given, their content too
   (``content.check_content``, PRD-288 §11.5): each records file and each described page's document;
6. the size: the manifest and the files together fit ``config.MODULE_PACKAGE_MAX_BYTES``;
7. the signature (``check_signature``): the ``automatos`` namespace needs one an active key
   verifies; any other may be unsigned, and a signature that does not verify is refused.

Every refusal is the host's one refusal, ``ManifestRefused``, with its code and a sentence for the
operator. Then it stores one row for the module id, replacing the one there. Two requests adding the
same new module at once can both find no row; the second one's insert meets the first's row, and it is
``PackageConflict`` with a sentence (the route's 409), storing nothing.

``remove_package`` ends the module everywhere, in one transaction: under a lock on the package's row it
switches the module off in every workspace that has it on (the rows stay, with the time it was switched
off), revokes every active key of the module in every workspace (``module_keys.revoke_keys_everywhere``),
pauses the module's agents in every workspace (PRD-290 §5.2: every copy stays, and its module's own source rows
stay, so a copy can say its module is no longer on this install), turns its skills off in every workspace
(``module_skills_off.disable_skills``), and deletes the package. So no key outlives its module's package, and adding the package again later
finds every workspace off with no key. Only the system-admin route reaches it.

Replacing and removing a package lock its row ``FOR UPDATE`` (``locked_package``) before anything else;
switching a module on locks it ``FOR SHARE`` before the workspace's row (``switching.switch_on``). So a
switch on and a removal of the same module run one after the other, and the order is always the package
row, then workspace rows.

Both write an ``audit_logs`` row in the caller's workspace, in the same transaction as the change.
``AuditService.log`` is not used: it commits on its own and swallows a failure, so a package could
change with no audit row. Here a failed audit write fails the change.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from types import MappingProxyType
from typing import Any, FrozenSet, Mapping, Optional, Tuple

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from config import config
from core.models.module_host import ModulePackage, WorkspaceModule
from core.workspaces.audit import AuditLog
from services.module_host.content import check_content
from services.module_host.core_version import check_core_version
from services.module_host.errors import ManifestRefused, shown
from services.module_host.manifest import Manifest, check_files, files_complete, parse_manifest
from services.module_host.manifest_cache import parsed_manifest
from services.module_host.module_keys import revoke_keys_everywhere
from services.module_host.module_paused import pause_copies
from services.module_host.module_skills_off import disable_skills
from services.module_host.needs import check_hard_needs
from services.module_host.partner_packs import disable_module_partner_packs
from services.module_host.signature import check_signature

logger = logging.getLogger(__name__)

PACKAGE_ADDED = "module:package_added"
PACKAGE_REPLACED = "module:package_replaced"
PACKAGE_REMOVED = "module:package_removed"
AUDIT_RESOURCE = "module"
ACTOR_PERSON = "user"
TEXT_ENCODING = "utf-8"

ANOTHER_MODULES_PATH = "The manifest names the module {module}; add it at /api/modules/{module_id}/package."
ADDED_AT_ONCE = ("{module} was added by another request at the same moment, so this package was not stored. "
                 "Look at the module again, then send this package again to replace it.")
UNIQUE_VIOLATION = "23505"  # Postgres's SQLSTATE for a row a unique index refuses
TOO_LARGE = ("The package holds {size} bytes, and this install takes at most {limit} "
             "(MODULE_PACKAGE_MAX_BYTES).")


class PackageConflict(Exception):
    """Another request added the same new module at the same moment; nothing was stored. The route's 409."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


@dataclass(frozen=True)
class PackageRequest:
    """What the operator sent: the path's module id, the manifest, the files (path to text), the
    signature envelope (or None) and whether the operator confirms the module's services run."""

    module_id: str
    manifest: Mapping[str, Any]
    files: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))
    signature: Optional[Mapping[str, Any]] = None
    services_confirmed: bool = False


@dataclass(frozen=True)
class Actor:
    """Who changed a package, for its audit row: the caller's workspace and ``users.id`` (or None)."""

    workspace_id: Any
    user_id: Optional[int]


def package_of(db: Session, module_id: str) -> Optional[ModulePackage]:
    """The package the install holds for ``module_id``, or None."""
    return db.get(ModulePackage, module_id)


def locked_package(db: Session, module_id: str, *, share: bool) -> Optional[ModulePackage]:
    """The package for ``module_id`` read again, its row locked until the transaction ends: ``FOR SHARE``
    to switch the module on (``share``), ``FOR UPDATE`` to replace or remove the package. None when the
    install holds none. Lock order on every path: this package row first, then workspace rows."""
    return (db.query(ModulePackage).filter(ModulePackage.module_id == module_id)
            .with_for_update(read=share).populate_existing().first())


def known_packages(db: Session) -> Tuple[ModulePackage, ...]:
    """Every package the install holds, by module id; their file texts are left unloaded (deferred)."""
    return tuple(db.query(ModulePackage).order_by(ModulePackage.module_id).all())


def known_ids(db: Session) -> FrozenSet[str]:
    """The id of every module the install knows."""
    return frozenset(module_id for (module_id,) in db.query(ModulePackage.module_id).all())


def manifest_of(package: ModulePackage) -> Manifest:
    """The package's stored manifest, parsed once per process until it changes (``manifest_cache``).
    ``ManifestRefused`` when it no longer reads."""
    return parsed_manifest(package.module_id, package.manifest or {})


def add_package(db: Session, request: PackageRequest, actor: Actor) -> ModulePackage:
    """Check ``request`` and store it as the module's package, replacing the one there.

    Raises ``ManifestRefused`` with what to change; nothing is stored then.
    """
    manifest = parse_manifest(dict(request.manifest))
    _same_id(request.module_id, manifest)
    check_core_version(manifest, config.AUTOMATOS_VERSION)
    check_hard_needs(manifest, known_ids(db))
    files = dict(request.files)
    if files:
        check_files(manifest, files)
        if files_complete(manifest, files):
            check_content(manifest, files)
    _fits_size(request.manifest, files)
    # Only an absent signature is unsigned: an empty object is a signature off its shape, refused.
    verdict = check_signature(db, manifest, None if request.signature is None else dict(request.signature))
    return _store(db, manifest, request, files, verdict.key_id, actor)


def remove_package(db: Session, module_id: str, actor: Actor) -> bool:
    """Delete the module's package and end the module in every workspace (module docstring), in one
    transaction; False when the install holds none. Every workspace's row stays, switched off."""
    # Lock order: the package row first (FOR UPDATE), then the workspace rows it switches off.
    package = locked_package(db, module_id, share=False)
    if package is None:
        return False
    switched_off = switch_off_everywhere(db, module_id)
    revoked = revoke_keys_everywhere(db, module_id)
    paused = pause_copies(db, module_id)  # PRD-290 §5.2: the copies stay, paused; the source rows stay too
    skills_off = disable_skills(db, module_id)  # and its skills stay, turned off, in every workspace
    packs_off = disable_module_partner_packs(db, None, module_id)  # partner packs stay, disabled, keeping creds
    details = {"version": package.version, "workspaces_switched_off": switched_off, "keys_revoked": revoked,
               "agents_paused": paused, "skills_disabled": skills_off, "partner_packs_disabled": packs_off}
    db.add(audit_row(actor, PACKAGE_REMOVED, module_id, details))
    db.delete(package)
    db.commit()
    logger.info("[module-host] package %s %s removed; off in %s workspaces, %s keys revoked",
                module_id, details["version"], switched_off, revoked)
    return True


def switch_off_everywhere(db: Session, module_id: str) -> int:
    """Switch ``module_id`` off in every workspace that has it on, in ``db``'s transaction (the caller
    commits); the rows stay, with the time it was switched off. How many. Only package removal calls it."""
    return (db.query(WorkspaceModule)
            .filter(WorkspaceModule.module_id == module_id, WorkspaceModule.is_on.is_(True))
            .update({WorkspaceModule.is_on: False, WorkspaceModule.switched_off_at: datetime.now(timezone.utc)},
                    synchronize_session=False))


def package_size(manifest: Mapping[str, Any], files: Mapping[str, str]) -> int:
    """The bytes a package holds: its manifest as compact JSON, and each file's path and text."""
    size = len(json.dumps(manifest, separators=(",", ":"), ensure_ascii=False).encode(TEXT_ENCODING))
    return size + sum(len(path.encode(TEXT_ENCODING)) + len(body.encode(TEXT_ENCODING)) for path, body in files.items())


def _same_id(module_id: str, manifest: Manifest) -> None:
    """The package is sent to its own module's path ('id' otherwise)."""
    if manifest.id != module_id:
        raise ManifestRefused("id", ANOTHER_MODULES_PATH.format(module=shown(manifest.id), module_id=manifest.id))


def _fits_size(manifest: Mapping[str, Any], files: Mapping[str, str]) -> None:
    """The manifest and the files fit ``MODULE_PACKAGE_MAX_BYTES`` ('size' otherwise)."""
    size, limit = package_size(manifest, files), config.MODULE_PACKAGE_MAX_BYTES
    if size > limit:
        raise ManifestRefused("size", TOO_LARGE.format(size=size, limit=limit))


def _store(db: Session, manifest: Manifest, request: PackageRequest, files: Mapping[str, str],
           key_id: Optional[str], actor: Actor) -> ModulePackage:
    # Lock order: the package row first (FOR UPDATE), as removing and switching on take it; no workspace row.
    package = locked_package(db, manifest.id, share=False)
    action = PACKAGE_ADDED if package is None else PACKAGE_REPLACED
    if package is None:
        package = ModulePackage(module_id=manifest.id)
        db.add(package)
    package.version = manifest.version
    package.manifest = dict(request.manifest)
    package.files = dict(files)
    package.all_files_stored = files_complete(manifest, files)  # each file given passed check_files
    package.signed_key_id = key_id
    package.services_confirmed = bool(request.services_confirmed)
    package.added_by = actor.user_id
    details = {"version": manifest.version, "files": len(files), "signed_key_id": key_id,
               "services_confirmed": package.services_confirmed}
    db.add(audit_row(actor, action, manifest.id, details, name=manifest.name))
    _commit_stored(db, action, manifest.id)
    db.refresh(package)
    logger.info("[module-host] package %s %s stored (%s)", manifest.id, manifest.version, action)
    return package


def _commit_stored(db: Session, action: str, module_id: str) -> None:
    """Commit the stored package; a new module another request added first is ``PackageConflict``."""
    try:
        db.commit()
    except IntegrityError as error:
        db.rollback()
        if action != PACKAGE_ADDED or not _unique_violation(error):
            raise
        logger.warning("[module-host] package %s was added by two requests at once; the second is refused", module_id)
        raise PackageConflict(ADDED_AT_ONCE.format(module=module_id)) from None


def _unique_violation(error: IntegrityError) -> bool:
    """Whether a unique index refused the write (psycopg2's ``pgcode``, psycopg's ``sqlstate``)."""
    orig = error.orig
    return (getattr(orig, "pgcode", None) or getattr(orig, "sqlstate", None)) == UNIQUE_VIOLATION


def audit_row(actor: Actor, action: str, module_id: str, details: Mapping[str, Any],
              name: Optional[str] = None) -> AuditLog:
    """An ``audit_logs`` row for a person's change to a module, in the actor's workspace: added to the
    caller's transaction so the row and the change commit together (switching.py, install_request.py)."""
    return AuditLog(workspace_id=actor.workspace_id, user_id=actor.user_id, actor_type=ACTOR_PERSON, action=action,
                    resource_type=AUDIT_RESOURCE, resource_id=module_id, resource_name=name or module_id,
                    details=dict(details))


__all__ = [
    "ADDED_AT_ONCE", "AUDIT_RESOURCE", "PACKAGE_ADDED", "PACKAGE_REMOVED", "PACKAGE_REPLACED", "Actor",
    "PackageConflict", "PackageRequest",
    "add_package", "audit_row", "known_ids", "known_packages", "locked_package", "manifest_of", "package_of",
    "package_size",
    "remove_package", "switch_off_everywhere",
]
