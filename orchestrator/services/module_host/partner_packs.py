"""Module-host ``partner-pack`` data socket validation and non-destructive toggle (PRD-295 S1.3).

- ``check_partner_packs(manifest, files)`` validates every JSON file listed in any
  ``socket == "partner-pack"`` data part via ``modules.tools.partner.pack.parse_pack``.
- ``enable_module_partner_packs(db, workspace_id, package, manifest)`` activates a module's
  partner packs when the module is switched on, preserving any previously bound ``credential_id``
  and ``agents``.
- ``disable_module_partner_packs(db, workspace_id, module_id)`` disables the module's partner
  packs when switched off without deleting rows or losing saved credentials.
"""

from __future__ import annotations

import json
import logging
from typing import Any, List, Mapping
from uuid import UUID

from modules.tools.partner.pack import PackError, PartnerPack, parse_pack
from modules.tools.partner.store import AGENTS_KEY, PACK_KEY, TOOL_ID_PREFIX, tool_id_for
from services.module_host.errors import ManifestRefused
from services.module_host.manifest import FORM_DATA, Manifest

logger = logging.getLogger(__name__)

PARTNER_PACK_SOCKET = "partner-pack"
MODULE_ID_KEY = "module_id"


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
    for part in manifest.parts:
        if part.socket != PARTNER_PACK_SOCKET or part.form != FORM_DATA:
            continue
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


def _package_files(package: Any) -> Mapping[str, str]:
    raw = getattr(package, "files", None)
    if isinstance(raw, Mapping):
        return {str(k): str(v) for k, v in raw.items()}
    return {}


def enable_module_partner_packs(
    db: Any,
    workspace_id: Any,
    package: Any,
    manifest: Manifest,
) -> int:
    """Register or re-enable a module's ``partner-pack`` parts without overwriting credentials."""
    from core.models.tool_assignments import WorkspaceToolConfig

    packs = check_partner_packs(manifest, _package_files(package))
    if not packs:
        return 0
    ws_uuid = workspace_id if isinstance(workspace_id, UUID) else UUID(str(workspace_id))
    count = 0
    for pack in packs:
        tid = tool_id_for(pack.name)
        row = (
            db.query(WorkspaceToolConfig)
            .filter(WorkspaceToolConfig.workspace_id == ws_uuid, WorkspaceToolConfig.tool_id == tid)
            .first()
        )
        if row is None:
            row = WorkspaceToolConfig(
                workspace_id=ws_uuid,
                tool_id=tid,
                display_name=pack.title,
                enabled=True,
                configuration={PACK_KEY: pack.as_stored(), AGENTS_KEY: [], MODULE_ID_KEY: manifest.id},
                cached_metadata={"version": pack.version, "tools": [t.name for t in pack.tools]},
            )
            db.add(row)
        else:
            existing_cfg = dict(row.configuration or {})
            row.display_name = pack.title
            row.enabled = True
            row.configuration = {
                **existing_cfg,
                PACK_KEY: pack.as_stored(),
                AGENTS_KEY: existing_cfg.get(AGENTS_KEY, []),
                MODULE_ID_KEY: manifest.id,
            }
            row.cached_metadata = {"version": pack.version, "tools": [t.name for t in pack.tools]}
        count += 1
    return count


def disable_module_partner_packs(db: Any, workspace_id: Any, module_id: str) -> int:
    """Disable partner packs owned by ``module_id`` while preserving their credentials & agent bindings."""
    from core.models.tool_assignments import WorkspaceToolConfig

    ws_uuid = workspace_id if isinstance(workspace_id, UUID) else UUID(str(workspace_id))
    rows = (
        db.query(WorkspaceToolConfig)
        .filter(
            WorkspaceToolConfig.workspace_id == ws_uuid,
            WorkspaceToolConfig.tool_id.like(f"{TOOL_ID_PREFIX}%"),
            WorkspaceToolConfig.enabled.is_(True),
        )
        .all()
    )
    disabled = 0
    for row in rows:
        cfg = row.configuration if isinstance(row.configuration, dict) else {}
        if cfg.get(MODULE_ID_KEY) == module_id:
            row.enabled = False
            disabled += 1
    return disabled
