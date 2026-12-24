"""POST /api/knowledge/upload reads text as UTF-8; a file in another encoding is turned away with what to do."""
from __future__ import annotations

import asyncio
from io import BytesIO
from types import SimpleNamespace as NS

import pytest
from starlette.datastructures import UploadFile

from api import knowledge_multimodal as api


@pytest.mark.parametrize("filename", ["notes.txt", "notes.md"])
@pytest.mark.parametrize("content", [
    "Café".encode("cp1252"),
    "Coffee".encode("utf-16"),
    # Without its opening mark it decodes as UTF-8, with a zero character beside each letter
    "Coffee".encode("utf-16-le"),
])
def test_the_upload_says_to_save_it_as_utf8(monkeypatch, filename, content):
    monkeypatch.setattr("core.llm.model_policy_install.check_install_provider", lambda _name: (False, "off"))
    monkeypatch.setattr(api, "create_multimodal_processor", lambda _key: NS())
    monkeypatch.setattr(api, "release_if_read_only", lambda _db: None)
    # No execute on this session: nothing may be stored
    upload = api.upload_document_multimodal(
        file=UploadFile(BytesIO(content), filename=filename), title=None, description=None,
        team_access=None, extract_tables=True, extract_images=True, extract_formulas=True,
        ctx=NS(workspace_id=None), db=NS(rollback=lambda: None))
    with pytest.raises(api.HTTPException) as refused:
        asyncio.run(upload)
    assert refused.value.status_code == 400
    assert refused.value.detail == "This file is not UTF-8 text. Save it as UTF-8 and upload it again."


def test_utf8_text_is_read_as_it_is(tmp_path):
    notes = tmp_path / "notes.txt"
    notes.write_bytes("Café, 10 €".encode("utf-8"))
    assert api._plain_text(str(notes)) == "Café, 10 €"
