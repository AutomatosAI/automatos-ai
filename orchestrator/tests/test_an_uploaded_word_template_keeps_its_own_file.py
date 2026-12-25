"""An uploaded Word template keeps its own file, and a platform starter is not edited in place.

* Two uploads named alike are two files, so the first template goes on making its own documents.
* The file has a copy in object storage, brought back before a document is made when this
  container's disk does not have it; only from the workspace's own templates folder.
* ``PUT /api/documents/templates/{id}`` on a platform starter is a 409 and changes nothing: the
  next seed would write the starter back. A person's own template is saved as before.
"""
from __future__ import annotations

import asyncio
import io
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

import modules.documents.brand_logo as bl
import modules.documents.generation_service as gs
from modules.documents.models import GeneratedDocument
from modules.documents.template_files import restore_template_file, store_template_file
from tests import test_prd251bw3_brand_style as style_tests

storage = style_tests.storage  # the api fixture's document store
api = style_tests.api  # the documents router, its session a MagicMock
WS, OTHER = style_tests.WS, style_tests.OTHER
TEMPLATES = "/api/documents/templates"


@pytest.fixture
def bucket(monkeypatch, storage):
    """Object storage held in memory: ``{key: bytes}``."""
    kept = {}
    client = SimpleNamespace(
        put_object=lambda Bucket, Key, Body, ContentType: kept.update({Key: Body}),
        get_object=lambda Bucket, Key: {"Body": io.BytesIO(kept[Key])},
    )
    monkeypatch.setattr(bl, "is_storage_configured", lambda: True)
    monkeypatch.setattr(bl, "ensure_bucket", lambda name: None)
    monkeypatch.setattr(bl, "get_s3_client", lambda: client)
    return kept


def _docx(text: str) -> bytes:
    docx = pytest.importorskip("docx")
    document, out = docx.Document(), io.BytesIO()
    document.add_paragraph(text)
    document.save(out)
    return out.getvalue()


def _upload(api, data: bytes, name: str):
    return api.client.post(f"{TEMPLATES}/upload", files={"file": ("template.docx", data)}, data={"name": name})


def test_two_templates_uploaded_under_one_file_name_keep_their_own_files(api):
    invoice, letter = _docx("Invoice for {{ client }}"), _docx("Dear {{ reader }}")
    assert _upload(api, invoice, "Invoice").status_code == 200
    answer = _upload(api, letter, "Letter")
    assert answer.status_code == 200 and answer.json()["variables_detected"] == ["reader"]

    first, second = (call.args[0] for call in api.db.add.call_args_list)
    assert (first.name, second.name) == ("Invoice", "Letter")
    assert Path(first.template_file_path).read_bytes() == invoice
    assert Path(second.template_file_path).read_bytes() == letter
    assert Path(first.template_file_path).parent == api.storage / str(WS) / "templates"


def test_only_a_docx_is_taken(api):
    refused = api.client.post(f"{TEMPLATES}/upload", files={"file": ("template.pdf", b"%PDF")}, data={"name": "x"})
    assert refused.status_code == 400 and api.db.add.call_args_list == []


def test_a_template_this_container_does_not_have_is_brought_back(bucket):
    path = Path(store_template_file(WS, b"the template"))
    assert list(bucket) == [f"workspaces/{WS}/templates/{path.name}"]
    path.unlink()
    restore_template_file(WS, str(path))
    assert path.read_bytes() == b"the template"


def test_only_the_workspaces_own_templates_are_brought_back(bucket, storage):
    path = Path(store_template_file(OTHER, b"theirs"))
    path.unlink()
    restore_template_file(WS, str(path))
    restore_template_file(WS, str(storage / str(WS) / "generated" / path.name))
    restore_template_file(WS, None)
    assert not path.exists() and not (storage / str(WS)).exists()


def test_the_file_is_back_before_a_word_document_is_made(bucket, monkeypatch):
    path = Path(store_template_file(WS, b"the template"))
    path.unlink()
    template = SimpleNamespace(id=uuid.uuid4(), name="Letter", format="docx", blocks=None, template_content=None,
                               template_file_path=str(path), data_schema=None)
    service = gs.DocumentGenerationService(None, WS)
    service.template_service = SimpleNamespace(get_template=lambda template_id, ws: template,
                                               get_template_by_name=lambda ws, name: template)
    found = []

    async def generate_docx(template, data, workspace_id, title, user_id=None):
        found.append(Path(template.template_file_path).read_bytes())
        return GeneratedDocument(path="letter.docx", format="docx", filename="letter.docx", size=1)

    monkeypatch.setattr(service, "generate_docx", generate_docx)
    asyncio.run(service.generate(title="Letter", format="docx", data={"reader": "Ana"}, workspace_id=WS,
                                 template_id=template.id))
    assert found == [b"the template"]


def _stored(api, created_by):
    row = SimpleNamespace(id=uuid.uuid4(), name="Letter", format="docx", blocks=None, description="As it was",
                          created_by=created_by, thumbnail_url=None, updated_at=None)
    api.db.query.return_value.filter.return_value.first.return_value = row
    return row


def test_a_platform_starter_is_not_edited_in_place(api):
    row = _stored(api, "system")
    answer = api.client.put(f"{TEMPLATES}/{row.id}", json={"description": "Mine now"})
    assert answer.status_code == 409 and "platform starter" in answer.json()["detail"]
    assert row.description == "As it was"
    api.db.commit.assert_not_called()


def test_a_persons_own_template_is_still_saved(api):
    row = _stored(api, "member-1")
    answer = api.client.put(f"{TEMPLATES}/{row.id}", json={"description": "Mine now"})
    assert answer.status_code == 200 and answer.json()["updated"] is True
    assert row.description == "Mine now"
