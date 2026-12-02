"""The operator's side of the module host: adding and removing a module's package (PRD-288 D24, §9.2).

A package is a module's manifest and the text of the files it lists. ``add_package`` checks it in
this order, and stores nothing until every check has passed:

1. the manifest (``parse_manifest``: its shape and the naming rule);
2. the path's id is the manifest's own;
3. the core version: refused only when this build's version is known and too old (D14);
4. the hard needs: every module it needs is one the install already knows, and the refusal names
   both modules;
5. the files given (``check_files``). None given is allowed: the module is then known and not
   present, so a workspace can ask for it;
6. the size: the manifest and the files together fit ``config.MODULE_PACKAGE_MAX_BYTES``;
7. the signature (``check_signature``): the ``automatos`` namespace needs one an active key
   verifies; any other may be unsigned, and a signature that does not verify is refused.

Then it stores one row for the module id, replacing the one there. ``remove_package`` deletes the row
and leaves every workspace's ``workspace_modules`` row as it was.

Both write an ``audit_logs`` row in the caller's workspace, in the same transaction as the change.
``AuditService.log`` is not used: it commits on its own and swallows a failure, so a package could
change with no audit row. Here a failed audit write fails the change.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, FrozenSet, Mapping, Optional, Tuple

from sqlalchemy.orm import Session

from config import config
from core.models.module_host import ModulePackage
from core.workspaces.audit import AuditLog
from services.module_host.core_version import core_satisfies
from services.module_host.manifest import Manifest, check_files, parse_manifest
from services.module_host.needs import missing_hard_needs
from services.module_host.signature import check_signature

logger = logging.getLogger(__name__)

PACKAGE_ADDED = "module:package_added"
PACKAGE_REPLACED = "module:package_replaced"
PACKAGE_REMOVED = "module:package_removed"
AUDIT_RESOURCE = "module"
TEXT_ENCODING = "utf-8"

# PackageRefused codes: what the operator must change.
ID_MISMATCH = "module_id_mismatch"
CORE_TOO_OLD = "core_too_old"
NEEDS_UNKNOWN = "needs_unknown_module"
TOO_LARGE = "package_too_large"


class PackageRefused(Exception):
    """A package the host will not store. ``code`` names the rule; ``message`` is for a person."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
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


def known_packages(db: Session) -> Tuple[ModulePackage, ...]:
    """Every package the install holds, by module id."""
    return tuple(db.query(ModulePackage).order_by(ModulePackage.module_id).all())


def known_ids(db: Session) -> FrozenSet[str]:
    """The id of every module the install knows."""
    return frozenset(module_id for (module_id,) in db.query(ModulePackage.module_id).all())


def manifest_of(package: ModulePackage) -> Manifest:
    """The package's stored manifest, read again. ``ManifestRefused`` when it no longer reads."""
    return parse_manifest(dict(package.manifest or {}))


def add_package(db: Session, request: PackageRequest, actor: Actor) -> ModulePackage:
    """Check ``request`` and store it as the module's package, replacing the one there.

    Raises ``ManifestRefused`` or ``PackageRefused`` with what to change; nothing is stored then.
    """
    manifest = parse_manifest(dict(request.manifest))
    _same_id(request.module_id, manifest)
    _core_fits(manifest)
    _needs_known(db, manifest)
    files = dict(request.files)
    if files:
        check_files(manifest, files)
    _fits_size(request.manifest, files)
    verdict = check_signature(db, manifest, dict(request.signature) if request.signature else None)
    return _store(db, manifest, request, files, verdict.key_id, actor)


def remove_package(db: Session, module_id: str, actor: Actor) -> bool:
    """Delete the module's package; False when the install holds none. Workspaces' rows stay."""
    package = package_of(db, module_id)
    if package is None:
        return False
    db.add(_audit_row(actor, PACKAGE_REMOVED, module_id, {"version": package.version}))
    db.delete(package)
    db.commit()
    logger.info("[module-host] package %s %s removed", module_id, package.version)
    return True


def package_size(manifest: Mapping[str, Any], files: Mapping[str, str]) -> int:
    """The bytes a package holds: its manifest as compact JSON, and each file's path and text."""
    size = len(json.dumps(manifest, separators=(",", ":"), ensure_ascii=False).encode(TEXT_ENCODING))
    return size + sum(len(path.encode(TEXT_ENCODING)) + len(body.encode(TEXT_ENCODING)) for path, body in files.items())


def _same_id(module_id: str, manifest: Manifest) -> None:
    if manifest.id != module_id:
        raise PackageRefused(ID_MISMATCH, f"The manifest names the module '{manifest.id}'; add it at "
                                          f"/api/modules/{manifest.id}/package.")


def _core_fits(manifest: Manifest) -> None:
    running = config.AUTOMATOS_VERSION
    verdict = core_satisfies(manifest.core_range, running)
    if verdict.known and not verdict.satisfied:
        raise PackageRefused(CORE_TOO_OLD, f"{manifest.id} needs Automatos {manifest.core_range}, and this "
                                           f"install runs {running}. Upgrade Automatos first.")


def _needs_known(db: Session, manifest: Manifest) -> None:
    missing = tuple(missing_hard_needs(manifest, known_ids(db) - {manifest.id}))
    if missing:
        names = ", ".join(missing)
        raise PackageRefused(NEEDS_UNKNOWN, f"{manifest.id} needs {names}, which this install does not know. "
                                            f"Add {names} first.")


def _fits_size(manifest: Mapping[str, Any], files: Mapping[str, str]) -> None:
    size, limit = package_size(manifest, files), config.MODULE_PACKAGE_MAX_BYTES
    if size > limit:
        raise PackageRefused(TOO_LARGE, f"The package holds {size} bytes, and this install takes at most "
                                        f"{limit} (MODULE_PACKAGE_MAX_BYTES).")


def _store(db: Session, manifest: Manifest, request: PackageRequest, files: Mapping[str, str],
           key_id: Optional[str], actor: Actor) -> ModulePackage:
    package = package_of(db, manifest.id)
    action = PACKAGE_ADDED if package is None else PACKAGE_REPLACED
    if package is None:
        package = ModulePackage(module_id=manifest.id)
        db.add(package)
    package.version = manifest.version
    package.manifest = dict(request.manifest)
    package.files = dict(files)
    package.signed_key_id = key_id
    package.services_confirmed = bool(request.services_confirmed)
    package.added_by = actor.user_id
    details = {"version": manifest.version, "files": len(files), "signed_key_id": key_id,
               "services_confirmed": package.services_confirmed}
    db.add(_audit_row(actor, action, manifest.id, details, name=manifest.name))
    db.commit()
    db.refresh(package)
    logger.info("[module-host] package %s %s stored (%s)", manifest.id, manifest.version, action)
    return package


def _audit_row(actor: Actor, action: str, module_id: str, details: Mapping[str, Any],
               name: Optional[str] = None) -> AuditLog:
    return AuditLog(workspace_id=actor.workspace_id, user_id=actor.user_id, actor_type="user", action=action,
                    resource_type=AUDIT_RESOURCE, resource_id=module_id, resource_name=name or module_id,
                    details=dict(details))


__all__ = [
    "AUDIT_RESOURCE", "CORE_TOO_OLD", "ID_MISMATCH", "NEEDS_UNKNOWN", "PACKAGE_ADDED", "PACKAGE_REMOVED",
    "PACKAGE_REPLACED", "TOO_LARGE", "Actor", "PackageRefused", "PackageRequest", "add_package", "known_ids",
    "known_packages", "manifest_of", "package_of", "package_size", "remove_package",
]
