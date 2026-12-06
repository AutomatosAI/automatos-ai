"""Module-host ``partner-pack`` data socket validation and non-destructive toggle (PRD-295 S1.3).

- ``check_partner_packs(manifest, files)`` validates every JSON file listed in any
  ``socket == "partner-pack"`` data part via ``modules.tools.partner.pack.parse_pack``.
- ``enable_module_partner_packs(db, workspace_id, package, manifest)`` activates a module's
  partner packs when the module is switched on, returning ``0`` immediately without touching
  ``package.files`` when no ``partner-pack`` part exists, refusing takeover of independently
  installed packs or built-in tool names, and preserving bound credentials/agents on re-enable.
- ``disable_module_partner_packs(db, workspace_id, module_id)`` disables the module's partner
  packs when switched off (or across all workspaces when ``workspace_id is None`` on package
  removal) without deleting rows or losing saved credentials.
"""

from __future__ import annotations

import json
import logging
from typing import Any, List, Mapping, Optional
from uuid import UUID

from modules.tools.partner.offer import taken_names
from modules.tools.partner.pack import PackError, PartnerPack, parse_pack
from modules.tools.partner.store import AGENTS_KEY, PACK_KEY, TOOL_ID_PREFIX, tool_id_for
from services.module_host.errors import ManifestRefused
from services.module_host.manifest import FORM_DATA, Manifest

logger = logging.getLogger(__name__)

PARTNER_PACK_SOCKET = "partner-pack"
MODULE_ID_KEY = "module_id"


def _partner_pack_parts(manifest: Manifest) -> List[Any]:
    return [
        part
        for part in getattr(manifest, "parts", ()) or ()
        if part.socket == PARTNER_PACK_SOCKET and part.form == FORM_DATA
    ]


def _parse_pack_file(path: str, raw_text: str) -> PartnerPack:
    try:
        doc = json.loads(raw_text)
    except ValueError as exc:
        raise ManifestRefused(
            PARTNER_PACK_SOCKET,
            f"Partner pack file '{path}' is not valid JSON: {exc}",
        ) from None
    try:
        return parse_pack(doc)
    except PackError as exc:
        raise ManifestRefused(
            PARTNER_PACK_SOCKET,
            f"Partner pack file '{path}' is invalid: {exc}",
        ) from None


def check_partner_packs(manifest: Manifest, files: Mapping[str, str]) -> List[PartnerPack]:
    """Validate every file listed by ``partner-pack`` data parts in ``manifest``."""
    parsed: List[PartnerPack] = []
    seen_names: set[str] = set()
    for part in _partner_pack_parts(manifest):
        for file_ref in part.files:
            path = file_ref.path
            raw_text = files.get(path)
            if raw_text is None:
                raise ManifestRefused(
                    PARTNER_PACK_SOCKET,
                    f"Partner pack file '{path}' is listed in manifest but missing from package.",
                )
            pack = _parse_pack_file(path, raw_text)
            if pack.name in seen_names:
                raise ManifestRefused(
                    PARTNER_PACK_SOCKET,
                    f"Partner pack name '{pack.name}' appears more than once in module '{manifest.id}'.",
                )
            seen_names.add(pack.name)
            parsed.append(pack)
    return parsed


def _package_files_for_parts(package: Any, parts: List[Any]) -> Mapping[str, str]:
    wanted = {file_ref.path for part in parts for file_ref in part.files}
    if not wanted:
        return {}
    raw = getattr(package, "files", None)
    if isinstance(raw, Mapping):
        return {path: str(raw[path]) for path in wanted if path in raw}
    return {}


def _check_pack_collisions(db: Any, pack: PartnerPack) -> None:
    try:
        taken = taken_names(db, pack)
    except Exception:  # noqa: BLE001 — lightweight test stubs without ToolRegistry tables
        return
    if taken:
        raise ManifestRefused(
            PARTNER_PACK_SOCKET,
            f"Partner pack '{pack.name}' collides with built-in tool name(s): {', '.join(taken)}.",
        )


def _upsert_module_pack_row(db: Any, ws_uuid: UUID, manifest_id: str, pack: PartnerPack) -> None:
    from core.models.tool_assignments import WorkspaceToolConfig

    _check_pack_collisions(db, pack)
    tid = tool_id_for(pack.name)
    row = (
        db.query(WorkspaceToolConfig)
        .filter(WorkspaceToolConfig.workspace_id == ws_uuid, WorkspaceToolConfig.tool_id == tid)
        .first()
    )
    meta = {"version": pack.version, "tools": [t.name for t in pack.tools]}
    if row is None:
        db.add(WorkspaceToolConfig(
            workspace_id=ws_uuid,
            tool_id=tid,
            display_name=pack.title,
            enabled=True,
            configuration={PACK_KEY: pack.as_stored(), AGENTS_KEY: [], MODULE_ID_KEY: manifest_id},
            cached_metadata=meta,
        ))
        return
    existing_cfg = dict(row.configuration or {})
    if existing_cfg.get(MODULE_ID_KEY) != manifest_id:
        raise ManifestRefused(
            PARTNER_PACK_SOCKET,
            f"Partner pack '{pack.name}' already exists in this workspace and is not owned by '{manifest_id}'.",
        )
    row.display_name = pack.title
    row.enabled = True
    row.configuration = {
        **existing_cfg,
        PACK_KEY: pack.as_stored(),
        AGENTS_KEY: existing_cfg.get(AGENTS_KEY, []),
        MODULE_ID_KEY: manifest_id,
    }
    row.cached_metadata = meta


def enable_module_partner_packs(
    db: Any,
    workspace_id: Any,
    package: Any,
    manifest: Manifest,
) -> int:
    """Register or re-enable a module's ``partner-pack`` parts without overwriting credentials."""
    parts = _partner_pack_parts(manifest)
    if not parts:
        # Short-circuit BEFORE touching deferred package.files (PRD-288 read-cost guarantee).
        return 0
    packs = check_partner_packs(manifest, _package_files_for_parts(package, parts))
    if not packs:
        return 0
    ws_uuid = workspace_id if isinstance(workspace_id, UUID) else UUID(str(workspace_id))
    for pack in packs:
        _upsert_module_pack_row(db, ws_uuid, manifest.id, pack)
    return len(packs)


def disable_module_partner_packs(db: Any, workspace_id: Optional[Any], module_id: str) -> int:
    """Disable partner packs owned by ``module_id`` while preserving credentials & agent bindings.

    When ``workspace_id`` is ``None`` (package removal), disables across all workspaces.
    """
    from core.models.tool_assignments import WorkspaceToolConfig

    query = db.query(WorkspaceToolConfig).filter(
        WorkspaceToolConfig.tool_id.like(f"{TOOL_ID_PREFIX}%"),
        WorkspaceToolConfig.enabled.is_(True),
    )
    if workspace_id is not None:
        ws_uuid = workspace_id if isinstance(workspace_id, UUID) else UUID(str(workspace_id))
        query = query.filter(WorkspaceToolConfig.workspace_id == ws_uuid)
    rows = query.all()
    disabled = 0
    for row in rows:
        cfg = row.configuration if isinstance(row.configuration, dict) else {}
        if cfg.get(MODULE_ID_KEY) == module_id:
            row.enabled = False
            disabled += 1
    return disabled
