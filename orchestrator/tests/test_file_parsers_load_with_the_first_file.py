"""The PDF and Word libraries load when a file is first parsed, not in every worker at start; and
nothing falls back to a PDF library that is not installed."""
from __future__ import annotations

import ast
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

INGESTION = Path(__file__).resolve().parents[1] / "modules" / "rag" / "ingestion"
PARSERS = {"pdfplumber", "docx", "openpyxl", "PyPDF2"}


def _imported(nodes):
    for node in nodes:
        if isinstance(node, ast.Import):
            yield from (alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            yield node.module.split(".")[0]


@pytest.mark.parametrize("path", sorted(INGESTION.rglob("*.py")), ids=lambda p: p.relative_to(INGESTION).as_posix())
def test_no_parser_is_imported_at_module_level(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    assert not PARSERS & set(_imported(tree.body))
    assert "PyPDF2" not in set(_imported(ast.walk(tree)))


class _Pdf:
    def __init__(self, words):
        self.pages = [NS(dedupe_chars=lambda: NS(extract_text=lambda: words))]

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


def test_a_pdf_with_no_text_and_one_that_cannot_be_read_both_say_so(monkeypatch):
    from modules.rag.ingestion.manager import DocumentProcessor

    reader = DocumentProcessor.__new__(DocumentProcessor)
    monkeypatch.setitem(sys.modules, "pdfplumber", NS(open=lambda _path: _Pdf("")))
    with pytest.raises(ValueError, match="no extractable text"):
        reader.extract_text_from_pdf("scan.pdf")

    def broken(_path):
        raise OSError("not a PDF")

    monkeypatch.setitem(sys.modules, "pdfplumber", NS(open=broken))
    with pytest.raises(OSError, match="not a PDF"):
        reader.extract_text_from_pdf("broken.pdf")
