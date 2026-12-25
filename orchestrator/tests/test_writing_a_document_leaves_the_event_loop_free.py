"""Writing a document runs off the event loop, and each document has a file of its own.

* A PDF is parsed, laid out and written on the one PDF thread: the loop goes on answering,
  two documents are never laid out at once, and the caller's context variables reach the page.
* A spreadsheet is written on a worker thread, and so is the last step of a PDF, a spreadsheet
  or a social file: the AI mark and the upload.
* A template's page is drawn on the PDF thread too, the database read by the caller's thread; so is a Word
  document, because a brand board prints its miniatures while it is drawn.
* No database connection is held while a page is drawn or a file is written.
* An agent's document is recorded from the loop, never by the thread that marks it.
* Two documents of one title made in the same second are two files.
"""
from __future__ import annotations

import asyncio
import contextvars
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

import pytest

import modules.documents.generation_service as gs
from modules.documents.embedded_charts import embed_charts
from modules.documents.models import GeneratedDocument
from modules.documents.pdf_writer import write_pdf
from services.brand_rules import forget_cached_kits

WS = UUID("00000000-0000-0000-0000-00000000d0c5")
LANGUAGE = contextvars.ContextVar("document_language", default="none")


class _Session:
    """A session whose one workspace never set a brand kit; it notes the threads that query it."""

    def __init__(self):
        self.threads = set()

    def get(self, model, key):
        return SimpleNamespace(settings={})

    def query(self, *entities):
        self.threads.add(threading.get_ident())
        return self

    def filter(self, *conditions):
        return self

    def order_by(self, *columns):
        return self

    def first(self):
        return None


class _Page:
    """Stands in for WeasyPrint's HTML and its laid-out document; ``steps`` records each call's thread."""

    def __init__(self, steps, seconds=0.0):
        self.steps, self.seconds = steps, seconds
        self.metadata = SimpleNamespace(authors=[])
        self._note("parse")

    def _note(self, step):
        self.steps.append((step, threading.get_ident(), LANGUAGE.get()))

    def render(self):
        self._note("render")
        time.sleep(self.seconds)
        return self

    def write_pdf(self, path):
        self._note("write")


@pytest.fixture(autouse=True)
def _files(tmp_path, monkeypatch):
    monkeypatch.setattr(gs, "GENERATED_DIR", str(tmp_path))
    monkeypatch.setattr(gs, "is_storage_configured", lambda: False)
    forget_cached_kits()
    yield
    forget_cached_kits()


def test_a_pdf_is_parsed_laid_out_and_written_off_the_loop_with_the_callers_context():
    steps = []

    async def go():
        LANGUAGE.set("pt")
        await write_pdf(lambda: _Page(steps), "report.pdf", _Session(), WS)

    asyncio.run(go())
    assert [step for step, _thread, _language in steps] == ["parse", "render", "write"]
    assert threading.get_ident() not in {thread for _step, thread, _language in steps}
    assert {language for _step, _thread, language in steps} == {"pt"}


def test_the_loop_answers_while_a_pdf_is_laid_out_and_two_pdfs_take_turns():
    first, second, order = [], [], []

    class _Turn(_Page):
        def _note(self, step):
            super()._note(step)
            order.append((id(self.steps), step))

    async def go():
        writes = asyncio.gather(
            write_pdf(lambda: _Turn(first, 0.2), "one.pdf", _Session(), WS),
            write_pdf(lambda: _Turn(second, 0.2), "two.pdf", _Session(), WS),
        )
        ticks = 0
        while not writes.done():
            await asyncio.sleep(0.01)
            ticks += 1
        await writes
        return ticks

    assert asyncio.run(go()) >= 5, "the loop stood still while the pages were laid out"
    owners = [owner for owner, _step in order]
    assert owners in ([id(first)] * 3 + [id(second)] * 3, [id(second)] * 3 + [id(first)] * 3)


def test_a_page_that_cannot_be_laid_out_is_a_runtime_error():
    def broken():
        raise ValueError("no such font")

    with pytest.raises(RuntimeError, match="PDF generation failed: no such font"):
        asyncio.run(write_pdf(broken, "report.pdf", _Session(), WS))


def test_a_templates_page_is_drawn_off_the_loop_and_the_database_read_on_it(monkeypatch):
    from modules.documents.blocks import validate_blocks

    drawn, inlined = [], []
    real_draw, real_kit = gs.render_document_html, gs.brand_kit_for_media_render

    def draw(*args, **kwargs):
        drawn.append(threading.get_ident())
        return real_draw(*args, **kwargs)

    def inline(kit):
        inlined.append(threading.get_ident())
        return real_kit(kit)

    monkeypatch.setattr(gs, "render_document_html", draw)
    monkeypatch.setattr(gs, "brand_kit_for_media_render", inline)
    session = _Session()
    page = validate_blocks({"blocks": [{"type": "text", "id": "t", "content": [{"type": "text", "text": "Hello"}]}]})
    html, unresolved, unknown = asyncio.run(
        gs.DocumentGenerationService(session, WS)._render_block_html(page, {}, WS, None, "Letter"))

    assert "Hello" in html and (unresolved, unknown) == ([], [])
    here = threading.get_ident()
    assert drawn and here not in drawn
    assert inlined and here not in inlined
    assert session.threads == {here}


def test_a_word_document_is_drawn_and_kept_off_the_loop(monkeypatch):
    seen = {}
    real_save = gs.save_document_docx

    def save(*args, **kwargs):
        seen["draw"] = threading.current_thread().name
        return real_save(*args, **kwargs)

    def upload(self, path, filename, workspace_id=None):
        seen["upload"] = threading.current_thread().name
        return False

    monkeypatch.setattr(gs, "save_document_docx", save)
    monkeypatch.setattr(gs.DocumentGenerationService, "_upload_to_s3", upload)
    template = SimpleNamespace(template_file_path=None, blocks={
        "blocks": [{"type": "text", "id": "t", "content": [{"type": "text", "text": "Hello"}]}]})
    session = _Session()
    result = asyncio.run(gs.DocumentGenerationService(session, WS).generate_docx(template, {}, WS, "Letter"))

    assert isinstance(result, GeneratedDocument) and result.format == "docx" and result.size > 0
    assert seen["draw"].startswith("document-pdf")
    assert threading.current_thread().name not in seen.values()
    assert session.threads == {threading.get_ident()}


def test_a_spreadsheet_is_written_and_kept_off_the_loop(monkeypatch):
    seen = {}
    real_write = gs.write_xlsx

    def write(*args, **kwargs):
        seen["write"] = threading.get_ident()
        return real_write(*args, **kwargs)

    def upload(self, path, filename, workspace_id=None):
        seen["upload"] = threading.get_ident()
        return False

    monkeypatch.setattr(gs, "write_xlsx", write)
    monkeypatch.setattr(gs.DocumentGenerationService, "_upload_to_s3", upload)
    result = asyncio.run(gs.DocumentGenerationService(_Session(), WS).generate_xlsx(
        {"columns": ["Coffee"], "rows": [["Guji"]]}, WS, title="Stock"))

    assert isinstance(result, GeneratedDocument) and result.size > 0
    assert set(seen) == {"write", "upload"} and threading.get_ident() not in seen.values()


class _Reads(_Session):
    """A session that notes each read in ``steps``."""

    def __init__(self, steps):
        super().__init__()
        self.steps = steps

    def get(self, model, key):
        self.steps.append("read")
        return super().get(model, key)

    def query(self, *entities):
        self.steps.append("read")
        return super().query(*entities)


def test_no_connection_is_held_while_a_pdf_is_drawn_and_written(monkeypatch):
    steps = []

    def draw(*_args, **_kwargs):
        steps.append("draw")
        return SimpleNamespace(html="<p>Hello</p>", unresolved=[])

    async def write(_build_page, path, _db, _workspace_id):
        steps.append("write")
        Path(path).write_bytes(b"%PDF-1.4")

    monkeypatch.setattr("core.utils.optional_deps.require_optional_module",
                        lambda *_args, **_kwargs: SimpleNamespace(HTML=_Page))
    monkeypatch.setattr(gs, "release_if_read_only", lambda _db: steps.append("released"))
    monkeypatch.setattr(gs, "render_document_html", draw)
    monkeypatch.setattr(gs, "write_pdf", write)
    template = SimpleNamespace(template_content=None, blocks={
        "blocks": [{"type": "text", "id": "t", "content": [{"type": "text", "text": "Hello"}]}]})
    asyncio.run(gs.DocumentGenerationService(_Reads(steps), WS).generate_pdf(template, {}, WS, "Letter"))
    assert steps[0] == "read" and steps[-4:] == ["released", "draw", "released", "write"]


def test_no_connection_is_held_while_a_spreadsheet_is_written(monkeypatch):
    steps = []
    real_write = gs.write_xlsx

    def write(*args, **kwargs):
        steps.append("write")
        return real_write(*args, **kwargs)

    monkeypatch.setattr(gs, "release_if_read_only", lambda _db: steps.append("released"))
    monkeypatch.setattr(gs, "write_xlsx", write)
    asyncio.run(gs.DocumentGenerationService(_Reads(steps), WS).generate_xlsx(
        {"columns": ["Coffee"], "rows": [["Guji"]]}, WS, title="Stock"))
    assert steps == ["read", "released", "write"]


def test_an_agents_document_is_recorded_from_the_loop_never_the_worker_thread(monkeypatch):
    import services.content_provenance as content_provenance

    recorded = []
    monkeypatch.setattr(content_provenance, "record_produced_file",
                        lambda *row: recorded.append((threading.get_ident(), row[0])))
    asyncio.run(gs.DocumentGenerationService(_Session(), WS).generate(
        title="Stock", format="xlsx", data={"columns": ["Coffee"], "rows": [["Guji"]]}, workspace_id=WS))
    assert recorded == [(threading.get_ident(), WS)]


def test_two_documents_of_one_title_made_in_one_second_are_two_files():
    service = gs.DocumentGenerationService(_Session(), WS)
    paths = {service._output_path(WS, "Invoice", "xlsx") for _ in range(20)}
    assert len(paths) == 20
    assert all(path.endswith("_Invoice.xlsx") for path in paths)


def test_a_chart_tag_becomes_its_picture_and_an_unknown_one_stays():
    page = embed_charts("<p>{{ chart:sales }}</p><p>{{ chart:costs }}</p>", {"_charts": {"sales": "QUJD"}})
    assert '<img src="data:image/png;base64,QUJD" style="max-width:100%"/>' in page
    assert "{{ chart:sales }}" not in page and "{{ chart:costs }}" in page
