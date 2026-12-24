"""POST /api/knowledge/search answers the items holding the words typed, not the newest ones."""
from __future__ import annotations

import asyncio
import threading
from datetime import datetime, timedelta
from io import BytesIO
from types import SimpleNamespace as NS
from uuid import UUID

import pytest
from sqlalchemy import text
from starlette.datastructures import UploadFile

from api import knowledge_multimodal as api
from api.knowledge_item_search import contains_pattern, matching_items

WS = "00000000-0000-0000-0000-0000000000a1"
OTHER = "00000000-0000-0000-0000-0000000000b2"
START = datetime(2026, 1, 1)
# As the migration declares them, as far as the search reads them; temporary, so they stand in for
# the real tables on this connection only.
TABLES = {
    "kb_formulas": "latex text, ascii_math text",
    "kb_tables": "markdown_representation text, caption text",
    "kb_images": "description text, caption text, alt_text text, detected_text text",
}


@pytest.mark.parametrize("typed, pattern", [
    ("*", None), ("", None), ("  ", None), (None, None),
    (" price ", "%price%"), ("50%_a", "%50\\%\\_a%"), ("\\frac", "%\\\\frac%"),
])
def test_what_is_typed_is_searched_as_it_stands(typed, pattern):
    assert contains_pattern(typed) == pattern


@pytest.fixture
def items(db_session):
    for name, columns in TABLES.items():
        db_session.execute(text(f"CREATE TEMPORARY TABLE {name} "  # noqa: S608 -- the constants above
                                f"(id serial, {columns}, created_at timestamp, workspace_id uuid) ON COMMIT DROP"))
    rows = [
        ("kb_formulas", {"latex": "\\frac{a}{b}", "ascii_math": "/{a}{b}"}, WS),
        ("kb_formulas", {"latex": "e = mc^2", "ascii_math": "e = mc**2"}, WS),
        ("kb_tables", {"markdown_representation": "| Roses | 50% off |", "caption": "Spring prices"}, WS),
        ("kb_images", {"description": "A chart of roses", "alt_text": "chart"}, WS),
        ("kb_tables", {"markdown_representation": "| Roses | theirs |"}, OTHER),
    ]
    for age, (table, values, workspace) in enumerate(rows):
        columns = ", ".join(values)
        db_session.execute(
            text(f"INSERT INTO {table} ({columns}, created_at, workspace_id) "  # noqa: S608 -- the constants above
                 f"VALUES ({', '.join(':' + c for c in values)}, :at, CAST(:ws AS uuid))"),
            {**values, "at": START - timedelta(days=age), "ws": workspace})
    return db_session


@pytest.mark.integration
@pytest.mark.parametrize("typed, kinds, found", [
    ("roses", None, ["table", "image"]),
    ("ROSES", ["image"], ["image"]),
    ("50%", None, ["table"]),
    ("spring", None, ["table"]),
    ("\\frac", None, ["formula"]),
    ("tulips", None, []),
    ("*", None, ["formula", "formula", "table", "image"]),
])
def test_only_the_workspaces_items_holding_it_come_back_newest_first(items, typed, kinds, found):
    assert [item["kb_type"] for item in matching_items(items, UUID(WS), typed, kinds, 50)] == found


def test_the_route_passes_on_what_was_typed(monkeypatch):
    asked = []
    monkeypatch.setattr(api, "matching_items", lambda _db, *args: asked.append(args) or [
        {"id": 1, "kb_type": "table", "title": "Table", "content_snippet": "| Roses |", "relevance_score": 1.0,
         "quality_score": 1.0, "created_at": START}])
    search = api.KnowledgeSearchRequest(query="roses", kb_types=["table"], limit=5)
    (result,) = api.search_knowledge(search, ctx=NS(workspace_id=UUID(WS)), db=None)
    assert asked == [(UUID(WS), "roses", ["table"], 5)]
    assert (result.id, result.kb_type, result.content_snippet) == (1, "table", "| Roses |")


def test_an_upload_is_parsed_in_a_thread(monkeypatch):
    threads = []

    def parse(_path, **_kinds):
        threads.append(threading.get_ident())
        raise RuntimeError("parsed far enough for this test")

    monkeypatch.setattr("core.llm.model_policy_install.check_install_provider", lambda _name: (False, "off"))
    monkeypatch.setattr(api, "create_multimodal_processor", lambda _key: NS(process_pdf_multimodal=parse))
    upload = api.upload_document_multimodal(
        file=UploadFile(BytesIO(b"%PDF"), filename="list.pdf"), title=None, description=None, team_access=None,
        extract_tables=True, extract_images=True, extract_formulas=True, ctx=NS(workspace_id=UUID(WS)),
        db=NS(rollback=lambda: None))
    with pytest.raises(api.HTTPException):
        asyncio.run(upload)
    assert threads and threading.get_ident() not in threads
