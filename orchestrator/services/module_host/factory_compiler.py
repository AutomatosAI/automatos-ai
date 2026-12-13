"""EXP-018 (IDEA-044): PDLC Module Factory deterministic compiler, A2UI 1.0 upgrader & package builder.

Bridges ``automatos-enterprise/module-kit`` skeletons with Core's full ``module_host`` validators
(``parse_manifest``, ``check_files``, ``content.check_content``) and ``a2ui-core`` so an agentic PDLC
sandbox or Studio Module Factory runs a closed-loop check until 0 errors and 0 placeholders remain.
"""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple

from services.a2ui_pages.library import check_with_library
from services.module_host.content import check_content
from services.module_host.errors import ManifestRefused
from services.module_host.manifest import check_files, parse_manifest
from services.module_host.page_format import as_a2ui, is_page_v1, module_surface_id
from services.module_host.records.declared import declared_of

PLACEHOLDER_MARKER = "FILL IN:"


@dataclass(frozen=True)
class CompileReport:
    ok: bool
    module_id: Optional[str]
    errors: List[str] = field(default_factory=list)
    page_count: int = 0
    native_a2ui_pages: int = 0
    record_types: List[str] = field(default_factory=list)
    skill_files: List[str] = field(default_factory=list)
    room_kind_files: List[str] = field(default_factory=list)
    package_bytes: int = 0


def sha256_text(text: str) -> str:
    """Return lowercase hex SHA-256 of UTF-8 encoded text (matching module-kit & Core manifest checks)."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def find_placeholders(manifest: Mapping[str, Any], files: Mapping[str, str]) -> List[str]:
    """Locate any remaining ``FILL IN:`` placeholders in ``manifest`` or any listed module file."""
    hits: List[str] = []
    manifest_text = json.dumps(manifest, ensure_ascii=False)
    if PLACEHOLDER_MARKER in manifest_text:
        hits.append("module.json contains remaining 'FILL IN:' placeholder(s)")
    for path in sorted(files):
        if PLACEHOLDER_MARKER in files[path]:
            hits.append(f"{path} contains remaining 'FILL IN:' placeholder(s)")
    return hits


def stamp_manifest(manifest: Mapping[str, Any], files: Mapping[str, str]) -> Dict[str, Any]:
    """Return a copy of ``manifest`` with every data part's file ``sha256`` stamped from ``files``."""
    updated = copy.deepcopy(dict(manifest))
    for part in (updated.get("module") or {}).get("parts") or []:
        if part.get("form") != "data":
            continue
        for entry in part.get("files") or []:
            path = entry.get("path")
            if path in files:
                entry["sha256"] = sha256_text(files[path])
    return updated


def upgrade_pages_to_a2ui(
    manifest: Mapping[str, Any],
    files: Mapping[str, str],
) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """Upgrade any legacy ``automatos-page/v1`` screen files to native A2UI 1.0 ``createSurface`` JSON and restamp."""
    module_id = str((manifest.get("module") or {}).get("id") or "")
    new_files = dict(files)
    for part in (manifest.get("module") or {}).get("parts") or []:
        if part.get("socket") != "screens" or part.get("form") != "data":
            continue
        for page in part.get("pages") or []:
            doc_path = page.get("document")
            page_id = page.get("id")
            if not doc_path or not page_id or doc_path not in new_files:
                continue
            parsed_doc = json.loads(new_files[doc_path])
            surface_id = module_surface_id(module_id, str(page_id))
            upgraded = as_a2ui(parsed_doc, surface_id)
            new_files[doc_path] = json.dumps(upgraded, indent=2, ensure_ascii=False) + "\n"
    return stamp_manifest(manifest, new_files), new_files


def _check_native_a2ui_screens(
    manifest: Mapping[str, Any],
    files: Mapping[str, str],
    *,
    check_a2ui_library: bool,
) -> Tuple[int, int, List[str]]:
    page_count = 0
    native_count = 0
    errors: List[str] = []
    for part in (manifest.get("module") or {}).get("parts") or []:
        if part.get("socket") != "screens" or part.get("form") != "data":
            continue
        for page in part.get("pages") or []:
            page_count += 1
            path = page.get("document")
            raw = files.get(path or "")
            if raw is None:
                errors.append(f"missing screen file {path}")
                continue
            doc = json.loads(raw)
            if is_page_v1(doc) or doc.get("version") != "1.0" or "createSurface" not in doc:
                errors.append(f"{path}: screen is not native A2UI 1.0 createSurface")
                continue
            native_count += 1
            if check_a2ui_library:
                try:
                    check_with_library(doc)
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"{path}: a2ui-core library check failed: {exc}")
    return page_count, native_count, errors


def _inventory_parts(manifest: Mapping[str, Any]) -> Tuple[List[str], List[str]]:
    skills: List[str] = []
    rooms: List[str] = []
    for part in (manifest.get("module") or {}).get("parts") or []:
        paths = [f.get("path", "") for f in part.get("files") or []]
        if part.get("socket") == "marketplace-item":
            skills.extend(p for p in paths if p.endswith("SKILL.md"))
        elif part.get("socket") == "rooms":
            rooms.extend(paths)
    return sorted(skills), sorted(rooms)


def compile_and_validate_module(
    manifest: Mapping[str, Any],
    files: Mapping[str, str],
    *,
    check_a2ui_library: bool = True,
) -> CompileReport:
    """Run closed-loop validation: placeholders, manifest, SHA-256 files, Core ``check_content``, and A2UI 1.0."""
    errors = find_placeholders(manifest, files)
    module_id: Optional[str] = (manifest.get("module") or {}).get("id")
    if errors:
        return CompileReport(ok=False, module_id=module_id, errors=errors)

    try:
        parsed = parse_manifest(manifest)
        check_files(parsed, files)
        check_content(parsed, files)
        declared = declared_of(parsed, files)
    except ManifestRefused as exc:
        return CompileReport(ok=False, module_id=module_id, errors=[f"{exc.code}: {exc.message}"])

    page_count, native_count, screen_errors = _check_native_a2ui_screens(
        manifest, files, check_a2ui_library=check_a2ui_library,
    )
    skills, rooms = _inventory_parts(manifest)
    pkg_bytes = len(json.dumps({"manifest": manifest, "files": files}, ensure_ascii=False).encode("utf-8"))
    return CompileReport(
        ok=not screen_errors,
        module_id=parsed.id,
        errors=screen_errors,
        page_count=page_count,
        native_a2ui_pages=native_count,
        record_types=sorted(t.name for t in declared.types),
        skill_files=skills,
        room_kind_files=rooms,
        package_bytes=pkg_bytes,
    )


def pack_module_package(
    manifest: Mapping[str, Any],
    files: Mapping[str, str],
    *,
    signature: Optional[Mapping[str, Any]] = None,
    check_a2ui_library: bool = True,
) -> Dict[str, Any]:
    """Validate and emit the single-JSON package body accepted by ``PUT /api/modules/{id}/package``."""
    report = compile_and_validate_module(manifest, files, check_a2ui_library=check_a2ui_library)
    if not report.ok:
        raise ValueError(f"Module {report.module_id} failed compile check: {'; '.join(report.errors)}")
    body: Dict[str, Any] = {"manifest": dict(manifest), "files": dict(files)}
    if signature is not None:
        body["signature"] = dict(signature)
    return body
