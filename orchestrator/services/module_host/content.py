"""PRD-288 §11.5 (D40) — a package's content, checked when every file it lists arrives.

``packages.add_package`` calls ``check_content`` after ``check_files``, only when every file the manifest lists
was given (``files_complete``): a package with no files yet is checked when they come. It reads every records
file (``records.declared.declared_of``, §11.1), then every described page's document against those types and
actions (``page_defaults.default_pages``, §11.4). The first problem refuses the package with what broke, and
nothing is stored.
"""
from __future__ import annotations

from typing import Mapping

from services.module_host.manifest import Manifest
from services.module_host.page_defaults import default_pages
from services.module_host.records.declared import declared_of


def check_content(manifest: Manifest, files: Mapping[str, str]) -> None:
    """``declared_of(manifest, files)``, then ``default_pages(manifest, files, declared)``. Raises
    ``ManifestRefused`` (``records`` or ``page``) naming the file and what broke."""
    declared = declared_of(manifest, files)
    default_pages(manifest, files, declared)


__all__ = ["check_content"]
