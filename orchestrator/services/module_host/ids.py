"""PRD-288 US-102 (§4.2, §9.1) — a module's id and the names everything it adds takes from it.

A module id is ``<namespace>.<slug>``. The namespace is a lower-case letter, then up to 19 lower-case letters or
digits, with no hyphen. The slug is a lower-case letter, then up to 29 lower-case letters, digits or single
hyphens, never two in a row and not ending with a hyphen (a Kubernetes namespace name ends with a letter or a
digit, and the slug ends it; a module's table names write a hyphen as one underscore and end the slug with two,
``built_in/tables.py``). So the cluster namespace of a module's service, ``automatos-m-<namespace>-<slug>``, is
at most 63 characters, a Kubernetes namespace's limit, and two ids never share one: with no hyphen in a namespace,
the first hyphen after
``automatos-m-`` always ends the namespace (``a-b.c`` and ``a.b-c`` would both have given ``automatos-m-a-b-c``).

Everything a module adds is named from its id (§4.2): its page ``/m/<namespace>/<slug>`` and the built-in pages
under it (``page_href``, §10.4), its built-in routes under ``/api/m/<namespace>/<slug>`` (PRD-288 §10.2), its
permission keys
``<id>:<name>``, its cluster namespace. The ``automatos`` namespace is reserved (``RESERVED_NAMESPACES``): a
manifest in it is taken only with Automatos's signature (``signature.py``, D13).
"""
from __future__ import annotations

import re
from typing import Any, NamedTuple, Optional, Tuple

from services.module_host.errors import ManifestRefused, shown

RESERVED_NAMESPACES: Tuple[str, ...] = ("automatos",)
ID_SEPARATOR = "."
KEY_SEPARATOR = ":"
PAGE_PREFIX = "/m"
API_PREFIX = "/api/m"
CLUSTER_NAMESPACE_PREFIX = "automatos-m-"
CLUSTER_NAMESPACE_MAX = 63
# A namespace: a letter, then up to 19 letters or digits, no hyphen. A slug: a letter, then up to 29 letters, digits
# or hyphens, never two hyphens in a row (the lookahead), the last a letter or a digit. The browser's copy of this
# pattern is identical.
NAMESPACE_GRAMMAR = r"[a-z][a-z0-9]{0,19}"
SLUG_GRAMMAR = r"(?![a-z0-9-]*--)[a-z](?:[a-z0-9-]{0,28}[a-z0-9])?"
_MODULE_ID = re.compile(rf"(?P<namespace>{NAMESPACE_GRAMMAR})\.(?P<slug>{SLUG_GRAMMAR})")
# A permission key's name: a lower-case letter, then up to 31 letters, digits, '_' or '-' (§9.1).
_KEY_NAME = re.compile(r"[a-z][a-z0-9_-]{0,31}")

DEFAULT_FIELD = "module.id"
NOT_AN_ID = (
    "{field} {value} is not a module id: write <namespace>.<slug>. The namespace is a lower-case letter, then "
    "lower-case letters or digits, no hyphen (up to 20 characters); the slug a lower-case letter, then lower-case "
    "letters, digits or single hyphens, not ending with a hyphen (up to 30 characters)."
)


class ModuleId(NamedTuple):
    """A module's id, split: ``str()`` gives ``namespace.slug``."""

    namespace: str
    slug: str

    def __str__(self) -> str:
        return f"{self.namespace}{ID_SEPARATOR}{self.slug}"


def parse_module_id(text: Any, *, field: str = DEFAULT_FIELD) -> ModuleId:
    """``text`` as a ModuleId; ``ManifestRefused`` ('id') naming ``field`` and the text when it breaks the rule."""
    match = _MODULE_ID.fullmatch(text) if isinstance(text, str) else None
    if match is None:
        raise ManifestRefused("id", NOT_AN_ID.format(field=field, value=shown(text)))
    return ModuleId(match["namespace"], match["slug"])


def is_module_id(text: Any) -> bool:
    """Whether ``text`` is a module id."""
    return isinstance(text, str) and _MODULE_ID.fullmatch(text) is not None


def page_path(module_id: str) -> str:
    """The module's own page, ``/m/<namespace>/<slug>``; ``ManifestRefused`` for a text that is no module id."""
    parsed = parse_module_id(module_id)
    return f"{PAGE_PREFIX}/{parsed.namespace}/{parsed.slug}"


def api_prefix(module_id: str) -> str:
    """The prefix of the module's built-in routes, ``/api/m/<namespace>/<slug>`` (§10.2); ``ManifestRefused`` for a
    text that is no module id."""
    parsed = parse_module_id(module_id)
    return f"{API_PREFIX}/{parsed.namespace}/{parsed.slug}"


def page_href(module_id: str, path: str) -> str:
    """A page of the module (§10.4): its own page ``/m/<namespace>/<slug>`` for the empty path, else
    ``/m/<namespace>/<slug>/<path>``. The manifest checked ``path`` (``manifest_pages.py``); ``ManifestRefused`` for a
    text that is no module id."""
    own = page_path(module_id)
    return f"{own}/{path}" if path else own


def cluster_namespace(module_id: str) -> str:
    """The cluster namespace of the module's service, ``automatos-m-<namespace>-<slug>`` (at most 63 characters)."""
    parsed = parse_module_id(module_id)
    return f"{CLUSTER_NAMESPACE_PREFIX}{parsed.namespace}-{parsed.slug}"


def permission_key_name(module_id: str, key: str) -> Optional[str]:
    """The ``<name>`` of the permission key ``<module_id>:<name>``; None when ``key`` is not a key of that id
    (another id's, none, or a name off its form)."""
    prefix = f"{module_id}{KEY_SEPARATOR}"
    if not isinstance(key, str) or not key.startswith(prefix):
        return None
    name = key[len(prefix):]
    return name if _KEY_NAME.fullmatch(name) else None


__all__ = [
    "API_PREFIX", "CLUSTER_NAMESPACE_MAX", "ModuleId", "RESERVED_NAMESPACES", "api_prefix", "cluster_namespace",
    "is_module_id", "page_href", "page_path", "parse_module_id", "permission_key_name",
]
