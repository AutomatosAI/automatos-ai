"""PRD-288 US-102 — the one error the module host raises when it refuses a manifest, a package or a signature.

A ``code`` says what kind of problem it is; the ``message`` is one sentence for a person that names the field and
the name that broke the rule. A name quoted in a message came from outside, so it is always shown through
``shown``: unsafe characters replaced and cut to a few dozen characters (``services.themes.contract.echo``, the
rule theme refusals already follow), inside double quotes.
"""
from __future__ import annotations

from typing import Any

from services.themes.contract import echo

# What each code means:
# 'shape'        the document is not a module's manifest the bundle format allows (its message is the format's)
# 'id'           a module id off the naming rule (the module's own, or one it needs), or a package sent to
#                another module's path
# 'needs'        a need that names the module itself, one in both lists, one twice, or one the install lacks
# 'part'         a part's socket, form, files, chart, images or needs break the part rules
# 'path'         a file's path is not a relative path inside the package, or appears twice
# 'permission'   a permission key outside the module's id, off its form, or listed twice
# 'scope'        a scope core cannot give a server key, or one listed twice
# 'files'        a package's files do not match the manifest
# 'core-version' the module needs a newer core than this install runs
# 'signature'    the signature is missing where it is required, malformed, or not verified
# 'size'         a package larger than this install takes (``MODULE_PACKAGE_MAX_BYTES``)
# 'records'      a records file breaks the format automatos-records/v1 or its rules (PRD-288 §11.1)
# 'page'         a described page's document is not an A2UI page core takes, or breaks its rules (PRD-288 §11.4,
#                PRD-300 §5.12), or is in the old format automatos-page/v1 after MODULE_PAGES_V1_UNTIL
# 'item'         a file of a marketplace-item part is not an agent or Playbook document, or a SKILL.md, a module may
#                bring (PRD-290 §5.2, services/module_host/brings.py)
# 'rooms'        a rooms part lists other than one file, or its file breaks the format automatos-room-kinds/v1 or its
#                rules (PRD-290 §5.4, services/module_host/room_kinds.py)
MANIFEST_REFUSAL_CODES = (
    "shape", "id", "needs", "part", "path", "permission", "scope", "files", "core-version", "signature", "size",
    "records", "page", "item", "rooms",
)


class ManifestRefused(ValueError):
    """A manifest, a package or a signature the host refuses. `code` is a short slug; `message` is one sentence
    for a person that names the field and the name that broke the rule."""

    code: str
    message: str

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def shown(value: Any) -> str:
    """``value`` as a refusal may quote it: text through ``echo``, anything else by its JSON type, in quotes."""
    if isinstance(value, str):
        return f'"{echo(value)}"'
    return f"a {type(value).__name__} value"


__all__ = ["MANIFEST_REFUSAL_CODES", "ManifestRefused", "shown"]
