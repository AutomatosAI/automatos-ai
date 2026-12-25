"""A report, workspace file, uploaded or generated document whose name is not plain ASCII downloads under that name."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from urllib.parse import unquote

import pytest

from api import document_generation, reports, workspace_files
from api.content_disposition import content_disposition

WS = "11111111-2222-3333-4444-555555555555"
CTX = SimpleNamespace(workspace_id=WS)
NAMES = ["relatório-março.md", "レポート.md", 'the "final" one.md', "line\nbreak.md"]


def test_a_plain_name_is_written_as_it_always_was():
    assert content_disposition("attachment", "q3 report.md") == 'attachment; filename="q3 report.md"'


def _download_report(monkeypatch, name):
    class _Reports:
        def __init__(self, db, workspace_id):
            pass

        async def get_report(self, report_id, include_content):
            return {"success": True, "report": {"content": "# Report", "file_path": f"reports/{name}"}}

    monkeypatch.setattr(reports, "ReportService", _Reports)
    return asyncio.run(reports.download_report(report_id="1", ctx=CTX, db=None))


def _open_file(monkeypatch, name):
    class _Worker:
        def __init__(self, workspace_id):
            pass

        async def download_file(self, path):
            return {"success": True, "content": b"text", "filename": name}

    monkeypatch.setattr(workspace_files, "WorkspaceClient", _Worker)
    return asyncio.run(workspace_files.get_file_raw(workspace_id=WS, path=name, ctx=CTX))


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("answer_for, kind", [(_download_report, "attachment"), (_open_file, "inline")])
def test_any_name_is_answered_and_kept(monkeypatch, answer_for, kind, name):
    header = answer_for(monkeypatch, name).headers["content-disposition"]

    assert header.startswith(f'{kind}; filename="') and header.isascii() and header.isprintable()
    assert unquote(header.split("filename*=UTF-8''")[1]) == name


GENERATED = ["Relatório_março.pdf", "レポート.pdf"]  # a generated file is named after its title


def _kept(header, name):
    return header.isascii() and unquote(header.split("filename*=UTF-8''")[1]) == name


class _Store:
    """The object store: it holds every file, and notes what each link was asked to answer with."""

    def __init__(self):
        self.asked = []

    def head_object(self, **_object):
        return {}

    def generate_presigned_url(self, _operation, Params, ExpiresIn):  # noqa: N803 -- the client's own names
        self.asked.append(Params["ResponseContentDisposition"])
        return "https://store.example.test/file"


@pytest.mark.parametrize("name", GENERATED)
def test_a_generated_document_on_disk_downloads_under_its_name(monkeypatch, tmp_path, name):
    folder = tmp_path / WS / "generated"
    folder.mkdir(parents=True)
    (folder / name).write_bytes(b"%PDF-1.4")
    monkeypatch.setattr(document_generation, "GENERATED_DIR", str(tmp_path))
    answer = asyncio.run(document_generation.serve_generated_file(filename=name, ctx=CTX))
    assert _kept(answer.headers["content-disposition"], name)


@pytest.mark.parametrize("name", GENERATED)
def test_a_generated_document_in_the_store_downloads_under_its_name(monkeypatch, tmp_path, name):
    store = _Store()
    monkeypatch.setattr(document_generation, "GENERATED_DIR", str(tmp_path))
    monkeypatch.setattr("core.storage.is_storage_configured", lambda: True)
    monkeypatch.setattr("core.storage.get_s3_client", lambda: store)
    monkeypatch.setattr("core.storage.get_public_s3_client", lambda: store)
    answer = asyncio.run(document_generation.serve_generated_file(filename=name, ctx=CTX))
    assert answer.status_code == 302 and _kept(store.asked[0], name)


@pytest.mark.parametrize("name", GENERATED)
def test_a_shared_links_document_downloads_under_its_name(monkeypatch, name):
    import modules.documents.generation_service as generation

    store = _Store()
    monkeypatch.setattr(generation, "is_storage_configured", lambda: True)
    monkeypatch.setattr(generation, "get_public_s3_client", lambda: store)
    made = SimpleNamespace(s3_key=f"workspaces/{WS}/generated-documents/{name}", filename=name)
    assert generation.DocumentGenerationService(None, WS).share_link(made)
    assert _kept(store.asked[0], name)


@pytest.mark.parametrize("name", GENERATED)
def test_an_uploaded_document_in_the_store_downloads_under_its_name(monkeypatch, name):
    import services.document_downloads as downloads

    store = _Store()
    monkeypatch.setattr(downloads, "is_storage_configured", lambda: True)
    monkeypatch.setattr(downloads, "get_s3_client", lambda: store)
    monkeypatch.setattr(downloads, "get_public_s3_client", lambda: store)
    document = SimpleNamespace(id=5, workspace_id=WS, filename=name, file_path=f"/uploads/{name}")
    assert downloads.stored_object_link(document, name, "url")["filename"] == name
    assert _kept(store.asked[0], name)
