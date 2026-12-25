"""POST /api/knowledge/upload reads PDFs and plain text; a Word file is turned away with a 400."""
from __future__ import annotations

import asyncio
from io import BytesIO
from types import SimpleNamespace as NS

import pytest
from starlette.datastructures import UploadFile

from api import knowledge_multimodal as api


@pytest.mark.parametrize("filename", ["terms.docx", "terms.doc", "TERMS.DOCX"])
def test_a_word_file_is_refused_with_what_can_be_sent(monkeypatch, filename):
    started = []
    monkeypatch.setattr("core.llm.model_policy_install.check_install_provider", lambda _name: (False, "off"))
    monkeypatch.setattr(api, "create_multimodal_processor", lambda _key: started.append(filename))
    upload = api.upload_document_multimodal(
        file=UploadFile(BytesIO(b"PK\x03\x04"), filename=filename), title=None, description=None, team_access=None,
        extract_tables=True, extract_images=True, extract_formulas=True, ctx=NS(workspace_id=None),
        db=NS(rollback=lambda: None))
    with pytest.raises(api.HTTPException) as refused:
        asyncio.run(upload)
    assert refused.value.status_code == 400
    assert refused.value.detail.endswith("Allowed: .pdf, .txt, .md")
    assert started == []
