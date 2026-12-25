"""PRD-288 §11.5 (D40) — a package's content, checked when every file it lists arrives.

``packages.add_package`` calls ``check_content`` after ``check_files``, only when every file the manifest lists
was given (``files_complete``): a package with no files yet is checked when they come. It reads every records
file (``records.declared.declared_of``, §11.1), then every described page's document against those types and
actions (``page_defaults.default_pages``, §11.4, an A2UI page since PRD-300 Wave 2; a page in the old format is
refused here after ``MODULE_PAGES_V1_UNTIL``), then every file a ``marketplace-item`` part brings (PRD-290 §5.2,
``brings.check_brought``), then every ``rooms`` file against the module's agent documents (PRD-290 §5.4,
``room_kinds.check_room_kinds``). The first problem refuses the package with what broke, and nothing is stored.
"""
from __future__ import annotations

from typing import Mapping

from services.module_host.brings import KIND_AGENT, check_brought
from services.module_host.manifest import Manifest
from services.module_host.module_workflows import check_module_workflows
from services.module_host.page_defaults import default_pages
from services.module_host.partner_packs import check_partner_packs
from services.module_host.records.declared import declared_of
from services.module_host.room_kinds import check_room_kinds


def check_content(manifest: Manifest, files: Mapping[str, str]) -> None:
    """``declared_of(manifest, files)``, then ``default_pages(manifest, files, declared, arriving=True)``, then
    ``check_brought(manifest, files)``, then ``check_room_kinds``, then ``check_partner_packs``, then
    ``check_module_workflows`` (PRD-320 US-404).
    Raises ``ManifestRefused`` naming the file and what broke."""
    declared = declared_of(manifest, files)
    default_pages(manifest, files, declared, arriving=True)
    brought = check_brought(manifest, files)
    check_room_kinds(manifest, files, frozenset(item.key for item in brought if item.kind == KIND_AGENT))
    check_partner_packs(manifest, files)
    check_module_workflows(manifest, files)


__all__ = ["check_content"]
