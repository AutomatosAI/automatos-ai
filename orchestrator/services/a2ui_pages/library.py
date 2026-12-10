"""PRD-300 §5.3 step 3 (D3): the message is valid A2UI 1.0 on core's catalogue, as the A2UI library says.

The only file that imports ``a2ui`` (a2ui-core, pinned in requirements.in), and only inside the functions that
use it: ``import main`` reaches this package, and a library that could not be imported must never stop the
application from starting or a test file from being collected.

* The library's catalog is built from ``catalogue.catalog_document()`` once (``Catalog.from_json``, protocol
  version 1.0 stated, since the library's default is 0.9) and kept.
* Each check makes a new ``MessageProcessor``: a processor keeps the surfaces it made, and a second surface with
  the same id is an error. It validates strictly (``STRICT_VALIDATION``): without a validation config the
  processor does not check components against the catalog.
* The library's refusal (an ``A2uiError``) becomes ``PageRefused('a2ui')`` with a sentence that says the document
  is not valid A2UI 1.0 and gives the library's own words, cut short. Anything else the library raises, a failed
  import among them, is logged and is a refusal too: a fault in the library never lets a document through and
  never becomes a 500.
"""
from __future__ import annotations

import copy
import functools
import logging
from typing import Any, Mapping, Optional

from services.a2ui_pages.catalogue import A2UI_VERSION, catalog_document
from services.a2ui_pages.errors import A2UI, PageRefused

logger = logging.getLogger(__name__)

LIBRARY_WORDS_MAX = 300
ELLIPSIS = "..."
NOT_A2UI = "{where}: the document is not valid A2UI {version} on core's catalogue. The A2UI library says: {words}"
LIBRARY_FAILED = ("{where}: the document could not be checked as A2UI {version} just now, so it is not saved. Try "
                  "again; if it keeps failing, tell the person who runs this install.")


@functools.lru_cache(maxsize=1)
def library_catalog() -> Any:
    """The library's catalog of core's catalogue, built once from ``catalog_document()`` as a 1.0 catalog."""
    from a2ui.core.catalog import Catalog

    return Catalog.from_json(catalog_document(), protocol_version=A2UI_VERSION)


def _process(message: Mapping[str, Any]) -> None:
    """Has a new processor, strict, holding core's catalog, process a copy of ``message``; the library raises what
    it refuses."""
    from a2ui.core.processing import MessageProcessor, MessageProcessorOptions
    from a2ui.core.validation import STRICT_VALIDATION

    processor = MessageProcessor(
        catalogs=[library_catalog()],
        options=MessageProcessorOptions(validation_config=STRICT_VALIDATION),
    )
    processor.process_messages([copy.deepcopy(dict(message))])


def _library_error() -> Optional[type]:
    """The library's own error type, or None when the library cannot be imported."""
    try:
        from a2ui.core.exceptions import A2uiError
    except ImportError:
        return None
    return A2uiError


def _cut(words: str) -> str:
    """The library's message as one line of at most ``LIBRARY_WORDS_MAX`` characters, ending with a full stop."""
    line = " ".join(words.split())
    if len(line) > LIBRARY_WORDS_MAX:
        line = line[:LIBRARY_WORDS_MAX - len(ELLIPSIS)].rstrip() + ELLIPSIS
    return line if line.endswith(".") else f"{line}."


def check_with_library(message: Mapping[str, Any], where: str = "the document") -> None:
    """Asks a2ui-core whether ``message`` is valid A2UI 1.0 on core's catalog. Raises ``PageRefused("a2ui",
    sentence)`` when the library refuses it, and when the library fails (logged)."""
    try:
        _process(message)
    except Exception as error:
        library_error = _library_error()
        if library_error is not None and isinstance(error, library_error):
            raise PageRefused(A2UI, NOT_A2UI.format(
                where=where, version=A2UI_VERSION, words=_cut(str(error)))) from error
        logger.exception("The A2UI library failed while checking a page document")
        raise PageRefused(A2UI, LIBRARY_FAILED.format(where=where, version=A2UI_VERSION)) from error


__all__ = ["check_with_library", "library_catalog"]
