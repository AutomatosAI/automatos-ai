"""What changed in a module since the last version Automatos signed, as the approver of a release reads it.

``trusted_earlier`` takes an earlier package (read from the registry, ``release_registry.py``) only once:

* it is ``{"manifest": {...}, "signature": {...}, ...}`` and core's own check (``manifest.parse_manifest``) reads
  its manifest, for the same module id, at the version the registry tag names;
* its signature envelope is exactly ``{form, algorithm, keyId, signature}`` with the module signature's form and
  algorithm, and core's own check (``signature_verify.verify(..., kind=SIGNS_MODULES)``) verifies it, by an active
  key of core's keys file that signs modules, the one ``keyId`` names, over that manifest's signed payload.

Anything else is ``Untrusted`` with one plain sentence. The files of the package are not read: the manifest lists
each file's sha256, and the signature covers the manifest.

``compare(before, after)`` is pure. ``before`` None (no earlier signed version) compares against nothing, so
everything the module asks for is new. It gives: scopes and permission keys added and removed; parts added and
removed (by socket and form, counted); service charts and images that are new or changed; changed needs (core
range, hard and optional modules); a changed publisher or name; files added, removed and changed, by path. It also
gives ``fields``: the path of every place the two manifests' documents differ, whatever the field (a description,
an icon, a page a part lists, a part's own needs). The signature covers the whole document, so the approver is never
told that nothing else changed when something did.
``Changes.asks_more`` is true when the module asks for more than before: a new scope, permission key, part, chart
or image, or a changed publisher.
"""
from __future__ import annotations

import os
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, Mapping, Optional, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from services.module_host.errors import ManifestRefused  # noqa: E402
from services.module_host.manifest import (  # noqa: E402
    FORM_SERVICE, Manifest, manifest_document, parse_manifest,
)
from services.module_host.signed_bytes import (  # noqa: E402
    ENVELOPE_KEYS, SIGNATURE_ALGORITHM, SIGNATURE_FORM, signed_payload,
)
from services.themes.signature_verify import (  # noqa: E402
    SIGNS_MODULES, SigningKey, SigningKeysError, load_keys, verify,
)

PACKAGE_MANIFEST, PACKAGE_SIGNATURE = "manifest", "signature"
NOT_A_PACKAGE = "Its version {version} in the registry is not a package with a manifest and a signature."
NOT_ITS_MANIFEST = "Its version {version} in the registry does not hold a manifest core's check takes for it."
NOT_SIGNED = "The signature of its version {version} in the registry does not verify with core's module keys."
KEYS_UNREADABLE = "Core's signing keys file can't be read, so no earlier version can be trusted."


class Untrusted(ValueError):
    """Why an earlier package is not trusted: one plain sentence."""


@dataclass(frozen=True)
class Trusted:
    """An earlier version whose signature core's check verifies: its manifest and the key that signed it."""

    manifest: Manifest
    key_id: str


def module_keys(keys_path: Optional[Path] = None) -> Sequence[SigningKey]:
    """Core's signing keys (``signature_verify.KEYS_PATH`` unless given); ``Untrusted`` when they can't be read."""
    try:
        return load_keys(keys_path)
    except SigningKeysError:
        raise Untrusted(KEYS_UNREADABLE) from None


def _envelope(raw: Any, version: str) -> Mapping[str, str]:
    """The envelope, once it is exactly the four keys, all text, with the module form and algorithm."""
    if not isinstance(raw, dict) or set(raw) != ENVELOPE_KEYS or not all(isinstance(v, str) for v in raw.values()):
        raise Untrusted(NOT_SIGNED.format(version=version))
    if raw["form"] != SIGNATURE_FORM or raw["algorithm"] != SIGNATURE_ALGORITHM:
        raise Untrusted(NOT_SIGNED.format(version=version))
    return raw


def trusted_earlier(package: Any, module_id: str, version: str, keys: Sequence[SigningKey]) -> Trusted:
    """The earlier package's manifest, once its signature verifies (module docstring); ``Untrusted`` otherwise."""
    if not isinstance(package, Mapping) or not isinstance(package.get(PACKAGE_MANIFEST), Mapping):
        raise Untrusted(NOT_A_PACKAGE.format(version=version))
    try:
        manifest = parse_manifest(package[PACKAGE_MANIFEST])
    except (ManifestRefused, RecursionError):
        raise Untrusted(NOT_ITS_MANIFEST.format(version=version)) from None
    if manifest.id != module_id or manifest.version != version:
        raise Untrusted(NOT_ITS_MANIFEST.format(version=version))
    envelope = _envelope(package.get(PACKAGE_SIGNATURE), version)
    verdict = verify(signed_payload(manifest), envelope["signature"], keys, kind=SIGNS_MODULES)
    if not verdict.verified or verdict.key_id != envelope["keyId"]:
        raise Untrusted(NOT_SIGNED.format(version=version))
    return Trusted(manifest=manifest, key_id=envelope["keyId"])


# --------------------------------------------------------------------------- the comparison


@dataclass(frozen=True)
class Changes:
    """What changed from one version of a module to the next (module docstring)."""

    scopes_added: Tuple[str, ...] = ()
    scopes_removed: Tuple[str, ...] = ()
    permissions_added: Tuple[str, ...] = ()
    permissions_removed: Tuple[str, ...] = ()
    parts_added: Tuple[str, ...] = ()
    parts_removed: Tuple[str, ...] = ()
    charts: Tuple[str, ...] = ()
    images: Tuple[str, ...] = ()
    needs: Tuple[str, ...] = ()
    publisher: Optional[Tuple[str, str]] = None
    name: Optional[Tuple[str, str]] = None
    files_added: Tuple[str, ...] = ()
    files_removed: Tuple[str, ...] = ()
    files_changed: Tuple[str, ...] = ()
    fields: Tuple[str, ...] = ()

    @property
    def asks_more(self) -> bool:
        """True when the module asks for more than before: the flagged kinds of change."""
        flagged = (self.scopes_added, self.permissions_added, self.parts_added, self.charts, self.images)
        return any(flagged) or self.publisher is not None


@dataclass(frozen=True)
class _View:
    """The parts of a manifest the comparison reads; the empty view stands for no earlier version."""

    scopes: Tuple[str, ...] = ()
    permissions: Tuple[str, ...] = ()
    parts: Tuple[str, ...] = ()
    charts: Tuple[str, ...] = ()
    images: Tuple[str, ...] = ()
    core_range: str = ""
    hard_needs: Tuple[str, ...] = ()
    optional_needs: Tuple[str, ...] = ()
    publisher: str = ""
    name: str = ""
    files: Tuple[Tuple[str, str], ...] = ()


def part_label(socket: str, form: str) -> str:
    """How a part is named: its socket and its form."""
    return f"{socket} ({form})"


def _view(manifest: Optional[Manifest]) -> _View:
    if manifest is None:
        return _View()
    services = [part for part in manifest.parts if part.form == FORM_SERVICE]
    return _View(
        scopes=manifest.scopes, permissions=manifest.permissions,
        parts=tuple(part_label(part.socket, part.form) for part in manifest.parts),
        charts=tuple(part.chart for part in services if part.chart),
        images=tuple(image for part in services for image in part.images),
        core_range=manifest.core_range, hard_needs=manifest.hard_needs, optional_needs=manifest.optional_needs,
        publisher=manifest.publisher, name=manifest.name,
        files=tuple((item.path, item.sha256) for part in manifest.parts for item in part.files),
    )


def _added(before: Sequence[str], after: Sequence[str]) -> Tuple[str, ...]:
    """What ``after`` holds more of than ``before``, in ``after``'s order (counted, so a second part counts)."""
    spare = Counter(before)
    added = []
    for value in after:
        if spare[value]:
            spare[value] -= 1
        else:
            added.append(value)
    return tuple(added)


def _needs(before: _View, after: _View) -> Tuple[str, ...]:
    """Each change of needs, as a line: the core range, hard and optional modules added and removed."""
    lines = []
    if before.core_range != after.core_range:
        lines.append(f"core: {before.core_range or '(none)'} -> {after.core_range}")
    for kind, old, new in (("modules", before.hard_needs, after.hard_needs),
                           ("optional", before.optional_needs, after.optional_needs)):
        lines += [f"{kind} added: {value}" for value in _added(old, new)]
        lines += [f"{kind} removed: {value}" for value in _added(new, old)]
    return tuple(lines)


def _changed_text(before: str, after: str) -> Optional[Tuple[str, str]]:
    return (before, after) if before != after else None


def _files(before: _View, after: _View) -> Dict[str, Tuple[str, ...]]:
    old, new = dict(before.files), dict(after.files)
    return {
        "files_added": tuple(path for path in new if path not in old),
        "files_removed": tuple(path for path in old if path not in new),
        "files_changed": tuple(path for path in new if path in old and old[path] != new[path]),
    }


def _differs(before: Any, after: Any, path: str) -> Iterator[str]:
    """The path of every place two JSON values differ: a key or an item on one side only, or another value."""
    if isinstance(before, dict) and isinstance(after, dict):
        for key in sorted(set(before) | set(after)):
            where = f"{path}.{key}" if path else str(key)
            if key in before and key in after:
                yield from _differs(before[key], after[key], where)
            else:
                yield where
    elif isinstance(before, list) and isinstance(after, list):
        for index in range(max(len(before), len(after))):
            where = f"{path}[{index}]"
            if index < len(before) and index < len(after):
                yield from _differs(before[index], after[index], where)
            else:
                yield where
    elif type(before) is not type(after) or before != after:
        yield path


def _fields(before: Optional[Manifest], after: Manifest) -> Tuple[str, ...]:
    """Every place ``after``'s document differs from ``before``'s (none when there is no earlier version: all of
    it is new, and the page shows the whole manifest)."""
    if before is None:
        return ()
    return tuple(_differs(manifest_document(before), manifest_document(after), ""))


def compare(before: Optional[Manifest], after: Manifest) -> Changes:
    """What changed from ``before`` (None: no earlier signed version) to ``after`` (module docstring)."""
    old, new = _view(before), _view(after)
    return Changes(
        scopes_added=_added(old.scopes, new.scopes), scopes_removed=_added(new.scopes, old.scopes),
        permissions_added=_added(old.permissions, new.permissions),
        permissions_removed=_added(new.permissions, old.permissions),
        parts_added=_added(old.parts, new.parts), parts_removed=_added(new.parts, old.parts),
        charts=tuple(chart for chart in new.charts if chart not in old.charts),
        images=tuple(image for image in new.images if image not in old.images),
        needs=_needs(old, new), publisher=_changed_text(old.publisher, new.publisher),
        name=_changed_text(old.name, new.name), fields=_fields(before, after), **_files(old, new),
    )
