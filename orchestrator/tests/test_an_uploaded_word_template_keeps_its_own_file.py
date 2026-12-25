"""An uploaded Word template's file has a copy in object storage, brought back before a document is made when this
container's disk does not have it; only from the workspace's own templates folder."""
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

storage = style_tests.storage  # the document store, in a folder of the test's own
WS, OTHER = style_tests.WS, style_tests.OTHER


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
