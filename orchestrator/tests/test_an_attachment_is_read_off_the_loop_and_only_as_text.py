"""An attached file is parsed in a thread, no further than the turn has room for, and a file that
is not text is reported as unreadable instead of being sent to the model as noise."""
from __future__ import annotations

import asyncio
import sys
import threading
from types import SimpleNamespace as NS
from uuid import uuid4

import pytest

from modules.attachments import resolver as resolver_module
from modules.attachments.extract import extract_text, is_extraction_failure

PPTX = "application/vnd.openxmlformats-officedocument.presentationml.presentation"
ODT = "application/vnd.oasis.opendocument.text"


@pytest.mark.parametrize("mime, content", [
    (PPTX, b"PK\x03\x04\x14\x00slides"), (ODT, b"PK\x03\x04mimetype"), ("application/octet-stream", b"ab\x00cd"),
])
def test_a_file_that_is_not_text_is_an_extraction_failure(mime, content):
    text = extract_text(content, mime, "deck.pptx")
    assert text == "[Binary file: deck.pptx]" and is_extraction_failure(text)


def test_an_unknown_type_that_is_text_is_still_read():
    assert extract_text("Größe: 3".encode(), "application/octet-stream", "notes.log") == "Größe: 3"


class _Pdf:
    def __init__(self, pages):
        self.read = []
        self.pages = [NS(extract_text=lambda n=n: self.read.append(n) or "x" * 100) for n in range(pages)]

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


def _pdf(monkeypatch, pages):
    pdf = _Pdf(pages)
    monkeypatch.setitem(sys.modules, "pdfplumber", NS(open=lambda _file: pdf))
    return pdf


def test_a_pdf_is_read_only_as_far_as_the_limit(monkeypatch):
    pdf = _pdf(monkeypatch, 50)
    text = extract_text(b"%PDF", "application/pdf", "long.pdf", max_chars=250)
    assert pdf.read == [0, 1, 2]
    assert text.endswith("[... truncated at 250 chars]") and len(text.split("\n\n[...")[0]) == 250


def test_a_pdf_that_fits_is_read_whole_and_not_marked_truncated(monkeypatch):
    pdf = _pdf(monkeypatch, 3)
    text = extract_text(b"%PDF", "application/pdf", "short.pdf", max_chars=10_000)
    assert pdf.read == [0, 1, 2] and "truncated" not in text


def test_the_resolver_parses_in_a_thread(monkeypatch):
    threads = []

    def read(_content, _mime, _filename, max_chars=None):
        threads.append(threading.get_ident())
        return f"at most {max_chars}"

    async def stored(_attachment_id, _workspace_id):
        return b"%PDF"

    monkeypatch.setattr(resolver_module, "extract_text", read)
    resolver = resolver_module.AttachmentResolver(store=NS(open=stored))
    ref = NS(attachment_id=uuid4(), mime="application/pdf", filename="long.pdf")
    part, used = asyncio.run(resolver._resolve_document(ref, uuid4(), 500))
    assert part["text"] == "### long.pdf\n\nat most 500" and used == len(part["text"])
    assert threads and threading.get_ident() not in threads
