"""PRD-288 §11.4 and §11.6 (D33, D41) — a page document: checked, its digest, and whether it is locked.

``checked_document(value, declared, page_ids, where=...)`` is the one check every page document passes: the module's
default when its package's files arrive (``module_host.page_defaults``) and a workspace's version whenever it is
saved. It runs three checks, each refusing its first problem with ``PageRefused`` and a sentence naming ``where``,
the component's id and the name that broke the rule:

1. the shape (``shape.py``, code 'shape'): the format, ``locked``, 1 to 40 components of the catalogue
   (``catalogue.py``) with only their own keys at any depth, ids once, a Button with exactly one of action and open;
2. the tree (``tree.py``, code 'tree'): one root, every child there, each other component the child of exactly one
   container, no loop, nothing left over;
3. the meaning (``meaning.py``, code 'name'): every type, field, action and page named is the module's, each field
   of a kind its property takes, each where value fitting its field.

It returns a new plain dict and never changes ``value``. Text is kept as the characters it was given.

``digest_of`` is the sha256 of a document's canonical JSON (sorted keys, compact, UTF-8: the bundle format's
``canonical.revision_of``), so key order never changes it. ``locked_by`` is §11.6's lock rule, and
``evidence_types_named`` the evidence types a document shows.
"""
from __future__ import annotations

from typing import Any, Dict, FrozenSet, Iterator, Mapping, Tuple

from services.described_pages.catalogue import COMPONENTS_KEY, LOCKED_KEY
from services.described_pages.errors import PAGE_REFUSAL_CODES, PageRefused
from services.described_pages.meaning import check_meaning
from services.described_pages.shape import check_shape
from services.described_pages.tree import check_tree
from services.marketplace_bundles.canonical import revision_of
from services.module_host.records.declared import Declared

TYPE_KEY = "type"
TILES_KEY = "tiles"


def checked_document(value: Any, declared: Declared, page_ids: FrozenSet[str], *, where: str) -> Dict[str, Any]:
    """``value`` as a page document that passes §11.4 against the module's types and actions (``declared``) and its
    pages (``page_ids``): a new plain dict. Raises ``PageRefused`` naming what broke, with ``where`` (a file path,
    or "the document") in the sentence."""
    check_shape(value, where)
    components = value[COMPONENTS_KEY]
    check_tree(components, where)
    check_meaning(components, declared, frozenset(page_ids), where)
    return _plain(value)


def digest_of(document: Mapping[str, Any]) -> str:
    """The sha256, in lower-case hex, of ``document``'s canonical JSON: the same for the same document whatever the
    order of its keys."""
    return revision_of(_plain(document))


def locked_by(document: Mapping[str, Any], declared: Declared) -> bool:
    """§11.6's lock rule: true when the document says ``"locked": true``, false when it says ``"locked": false``, and
    otherwise true exactly when one of its components (or a tile) names a record type marked ``evidence``."""
    said = document.get(LOCKED_KEY)
    if isinstance(said, bool):
        return said
    return bool(evidence_types_named(document, declared))


def evidence_types_named(document: Mapping[str, Any], declared: Declared) -> Tuple[str, ...]:
    """The record types marked ``evidence`` that the document's components and tiles name, each once, in order."""
    return tuple(dict.fromkeys(name for name in _types_named(document) if _is_evidence(declared, name)))


def _types_named(document: Mapping[str, Any]) -> Iterator[Any]:
    """Every record type name the document's components and tiles give, in order."""
    for item in document.get(COMPONENTS_KEY) or ():
        if TYPE_KEY in item:
            yield item[TYPE_KEY]
        for tile in item.get(TILES_KEY) or ():
            yield tile.get(TYPE_KEY)


def _is_evidence(declared: Declared, name: Any) -> bool:
    """Whether ``name`` is a record type the module declares with ``evidence`` true."""
    record_type = declared.type(name) if isinstance(name, str) else None
    return record_type is not None and record_type.evidence


def _plain(value: Any) -> Any:
    """``value`` as plain JSON data: each mapping a new dict, each list or tuple a new list."""
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


__all__ = ["PAGE_REFUSAL_CODES", "PageRefused", "checked_document", "digest_of", "evidence_types_named", "locked_by"]
