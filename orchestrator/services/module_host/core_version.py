"""PRD-288 US-102 (§9.1 "The core version", D14) — whether this core is new enough for a module.

A manifest's ``needs.core`` is ``>=X.Y.Z`` only. Core's version is ``config.AUTOMATOS_VERSION``: on a release build
``X.Y.Z``, or ``X.Y.Z-suffix`` for a release candidate (``scripts/ci/release_version.py``); on any other build
``dev`` or a commit id, which cannot be compared.

``core_satisfies`` answers ``CoreVersion(known, satisfied)``:

* a release build is compared by semantic versioning: ``X.Y.Z`` satisfies ``>=X.Y.Z``, and a candidate
  ``X.Y.Z-rc.1`` comes before its release, so it does not;
* a build that is not ``X.Y.Z[-suffix]`` gives ``known=False, satisfied=True``: the module is accepted and its row
  says the version is unknown.

``check_core_version`` refuses (``ManifestRefused`` 'core-version') a module a known core is too old for, naming
the module, what it needs and what this install runs.
"""
from __future__ import annotations

import re
from typing import Any, NamedTuple, Tuple

from services.module_host.errors import ManifestRefused, shown
from services.module_host.manifest import Manifest

_NUMBER = r"(0|[1-9][0-9]{0,8})"
_RANGE = re.compile(rf">={_NUMBER}\.{_NUMBER}\.{_NUMBER}")
_RUNNING = re.compile(rf"{_NUMBER}\.{_NUMBER}\.{_NUMBER}(-[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?")

NOT_A_RANGE = "needs.core {value} is not a core version a module can need: write >=X.Y.Z."
TOO_OLD = "{module} needs Automatos {needs}, and this install runs {running}."


class CoreVersion(NamedTuple):
    """Whether core's version could be compared (``known``) and, when it could, whether it is new enough."""

    known: bool
    satisfied: bool


def _needed(range_text: Any) -> Tuple[int, int, int]:
    """The X.Y.Z a ``>=X.Y.Z`` range needs; ``ManifestRefused`` ('core-version') for anything else."""
    match = _RANGE.fullmatch(range_text) if isinstance(range_text, str) else None
    if match is None:
        raise ManifestRefused("core-version", NOT_A_RANGE.format(value=shown(range_text)))
    return int(match[1]), int(match[2]), int(match[3])


def core_satisfies(range_text: str, running: str) -> CoreVersion:
    """Whether core at ``running`` (``config.AUTOMATOS_VERSION``) satisfies ``range_text`` (``>=X.Y.Z`` only)."""
    needed = _needed(range_text)
    match = _RUNNING.fullmatch(running) if isinstance(running, str) else None
    if match is None:
        return CoreVersion(known=False, satisfied=True)
    have = (int(match[1]), int(match[2]), int(match[3]))
    candidate = match[4] is not None
    return CoreVersion(known=True, satisfied=have > needed or (have == needed and not candidate))


def check_core_version(manifest: Manifest, running: str) -> CoreVersion:
    """``core_satisfies`` for the manifest; ``ManifestRefused`` ('core-version') when a known core is too old."""
    answer = core_satisfies(manifest.core_range, running)
    if not answer.satisfied:
        raise ManifestRefused("core-version", TOO_OLD.format(
            module=shown(manifest.id), needs=shown(manifest.core_range), running=shown(running)))
    return answer


__all__ = ["CoreVersion", "check_core_version", "core_satisfies"]
