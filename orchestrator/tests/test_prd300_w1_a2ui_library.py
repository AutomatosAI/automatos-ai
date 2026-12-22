"""PRD-300 W1 (US-102, D3): the A2UI library's own check, its refusal and its fault.

The library's refusal is ``PageRefused('a2ui')`` with its words cut short; anything else it raises (a fault, a
failed import) is logged and refused too, never a document let through and never a 500. Only ``library.py`` imports
``a2ui``, and only inside its functions. The fault cases replace the package's own seam (``library._process``).
"""
from __future__ import annotations

import ast
import logging
import sys
from pathlib import Path

import pytest

from services.a2ui_pages import library
from services.a2ui_pages.catalogue import DASHBOARD
from services.a2ui_pages.document import PageRefused, checked_page
from services.a2ui_pages.library import LIBRARY_WORDS_MAX, check_with_library
from tests import helpers_prd300_a2ui as h

PACKAGE = Path(library.__file__).resolve().parent
LIBRARY_SAYS = "The A2UI library says: "
FAULT_DETAIL = "internal detail 4242"


def _refusal(message=None, where=h.WHERE) -> PageRefused:
    with pytest.raises(PageRefused) as refused:
        check_with_library(h.dashboard() if message is None else message, where)
    return refused.value


def _library_refuses(monkeypatch, words: str) -> None:
    from a2ui.core.exceptions import A2uiValidationError

    def refuse(message):
        raise A2uiValidationError(words)

    monkeypatch.setattr(library, "_process", refuse)


def _library_fails(monkeypatch) -> None:
    def fail(message):
        raise RuntimeError(FAULT_DETAIL)

    monkeypatch.setattr(library, "_process", fail)


def test_the_library_refuses_a_page_with_no_root():
    document = h.dashboard()
    h.component(document, "root")["id"] = "top"
    before = h.copied(document)
    refused = _refusal(document)
    assert refused.code == "a2ui"
    assert refused.message.startswith(f"{h.WHERE}: the document is not valid A2UI 1.0 on core's catalogue. ")
    assert LIBRARY_SAYS in refused.message and "root" in refused.message.split(LIBRARY_SAYS)[1]
    assert refused.message.endswith(".")
    assert document == before


def test_the_library_refusal_gives_its_words_on_one_line_with_a_full_stop(monkeypatch):
    _library_refuses(monkeypatch, "Invalid path syntax:\n   'feeds/~2'")
    refused = _refusal()
    assert refused.code == "a2ui"
    assert refused.message.endswith(f"{LIBRARY_SAYS}Invalid path syntax: 'feeds/~2'.")


def test_a_long_library_refusal_is_cut_short(monkeypatch):
    _library_refuses(monkeypatch, "word " * 400)
    refused = _refusal()
    words = refused.message.split(LIBRARY_SAYS)[1]
    assert len(words) <= LIBRARY_WORDS_MAX
    assert words.endswith("...")
    assert "\n" not in refused.message


def test_a_library_refusal_through_checked_page_is_a2ui(monkeypatch):
    _library_refuses(monkeypatch, "Component 'title' is not valid.")
    with pytest.raises(PageRefused) as refused:
        checked_page(h.dashboard(), kind=DASHBOARD, surface_id=h.SURFACE_ID, where=h.WHERE)
    assert refused.value.code == "a2ui"
    assert refused.value.message.endswith(f"{LIBRARY_SAYS}Component 'title' is not valid.")


def test_a_library_fault_is_logged_and_refused_without_its_detail(monkeypatch, caplog):
    _library_fails(monkeypatch)
    with caplog.at_level(logging.ERROR, logger=library.__name__):
        refused = _refusal()
    assert refused.code == "a2ui"
    assert refused.message.startswith(f"{h.WHERE}: the document could not be checked as A2UI 1.0 just now")
    assert FAULT_DETAIL not in refused.message
    assert isinstance(refused.__cause__, RuntimeError)
    records = [record for record in caplog.records if record.name == library.__name__]
    assert records and records[0].levelno == logging.ERROR and records[0].exc_info is not None


def test_a_library_fault_through_checked_page_is_refused(monkeypatch):
    _library_fails(monkeypatch)
    document = h.dashboard()
    before = h.copied(document)
    with pytest.raises(PageRefused) as refused:
        checked_page(document, kind=DASHBOARD, surface_id=h.SURFACE_ID, where=h.WHERE)
    assert refused.value.code == "a2ui"
    assert FAULT_DETAIL not in refused.value.message
    assert document == before


def test_a_library_that_cannot_be_imported_refuses(monkeypatch):
    monkeypatch.setitem(sys.modules, "a2ui.core.processing", None)
    refused = _refusal()
    assert refused.code == "a2ui"
    assert "could not be checked" in refused.message


def test_a_library_whose_errors_cannot_be_imported_refuses(monkeypatch):
    _library_fails(monkeypatch)
    monkeypatch.setitem(sys.modules, "a2ui.core.exceptions", None)
    refused = _refusal()
    assert refused.code == "a2ui"
    assert "could not be checked" in refused.message


def test_the_library_catalog_is_built_once():
    assert library.library_catalog() is library.library_catalog()


def _a2ui_imports(tree: ast.Module):
    """Every import of ``a2ui`` in ``tree``: (whether it is at the module's top level, the module named)."""
    top = set(map(id, tree.body))
    found = []
    for node in ast.walk(tree):
        names = []
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""]
        found.extend((id(node) in top, name) for name in names if name.split(".")[0] == "a2ui")
    return found


def test_only_library_imports_a2ui_and_only_inside_its_functions():
    importing = {}
    for path in sorted(PACKAGE.glob("*.py")):
        imports = _a2ui_imports(ast.parse(path.read_text(encoding="utf-8")))
        if imports:
            importing[path.name] = imports
    assert set(importing) == {"library.py"}
    assert all(not at_top for at_top, _ in importing["library.py"])
