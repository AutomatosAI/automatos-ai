"""Code graph projects: the repository address is checked before it is stored, and answers stay bounded.

- POST /api/code-graph/index/github answers 400 for an address or branch the clone would refuse
  (an address with a name or token in it, a host off the list, a branch starting with a dash),
  and stores nothing.
- CodeGraphService.index_github_project and platform_codegraph_index refuse the same before
  anything is stored.
- A project's address is listed without the user-info part of its authority.
- The architecture overview lists at most ARCHITECTURE_MAX_FILES files and
  ARCHITECTURE_MAX_SYMBOLS symbols, and says how many more there are.

Pure: the session and the service are stand-ins that record what they are asked; no database.
"""
from __future__ import annotations

import asyncio
from datetime import datetime
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException

import tests.conftest as _conftest
_conftest._restore_real_app_modules()

from api import codegraph as codegraph_api  # noqa: E402
from modules.codegraph import project_checks  # noqa: E402
from modules.codegraph.codegraph_service import CodeGraphService  # noqa: E402
from modules.tools.discovery import handlers_codegraph  # noqa: E402

ADDRESS_WITH_TOKEN = "https://someone:example-token@github.com/acme/app.git"
REFUSED = [(ADDRESS_WITH_TOKEN, "main"), ("https://example.test/acme/app.git", "main"),
           ("https://github.com/acme/app.git", "--upload-pack=x")]


class _RecordingDb:
    """A session that records every statement and answers each with the next prepared result."""

    def __init__(self, *results):
        self.statements = []
        self._results = list(results)

    def execute(self, statement, params=None):
        self.statements.append(str(statement))
        rows = self._results.pop(0) if self._results else []
        return NS(fetchone=lambda: rows[0] if rows else None, fetchall=lambda: rows)

    def commit(self):
        self.statements.append("COMMIT")


def _service(db):
    service = CodeGraphService.__new__(CodeGraphService)  # no embedding manager: nothing here embeds
    service.db = db
    return service


@pytest.mark.parametrize("url, branch", REFUSED)
def test_the_index_route_refuses_the_address_with_400_and_stores_nothing(monkeypatch, url, branch):
    limited = MagicMock()
    monkeypatch.setattr(codegraph_api, "check_rate_limit", limited)
    db = _RecordingDb()
    request = codegraph_api.IndexGitHubRequest(project_name="app", github_url=url, branch=branch)

    with pytest.raises(HTTPException) as refused:
        asyncio.run(codegraph_api.index_github_repository(request=request, ctx=NS(workspace_id="ws-1"),
                                                          service=_service(db)))

    assert refused.value.status_code == 400
    assert db.statements == [] and not limited.called


@pytest.mark.parametrize("url, branch", REFUSED)
def test_the_service_refuses_the_address_before_storing_a_project(url, branch):
    db = _RecordingDb()

    with pytest.raises(ValueError, match="refused"):
        asyncio.run(_service(db).index_github_project("app", url, branch=branch, workspace_id="ws-1"))

    assert db.statements == []


def test_the_index_tool_refuses_the_address_before_calling_the_service(monkeypatch):
    service = MagicMock()
    monkeypatch.setattr(handlers_codegraph, "_service", lambda _db: service)

    out = asyncio.run(handlers_codegraph.codegraph_index(None, "ws-1", {"project": "app",
                                                                        "github_url": ADDRESS_WITH_TOKEN}))

    assert out == {"success": False, "error": "Repository address refused: URL must not contain embedded credentials."}
    assert not service.method_calls


def _project_row(source_url):
    return NS(id=7, name="app", source_type="github", source_url=source_url, branch="main", language="python",
              total_files=1, total_symbols=1, total_relationships=0, last_indexed=datetime(2026, 12, 1),
              index_duration_seconds=1.0, status="ready", auto_reindex=False, created_at=None)


def test_a_listed_project_address_carries_no_user_info():
    projects = _service(_RecordingDb([_project_row(ADDRESS_WITH_TOKEN)])).list_projects(workspace_id="ws-1")

    assert projects[0]["source_url"] == "https://github.com/acme/app.git"


@pytest.mark.parametrize("stored, listed", [
    ("https://github.com/acme/app.git", "https://github.com/acme/app.git"),
    ("https://example-token@github.com/acme/app", "https://github.com/acme/app"),
    ("https://a@b@github.com/acme/app", "https://github.com/acme/app"),
    ("https://github.com/acme/app?ref=a@b", "https://github.com/acme/app?ref=a@b"),
    (None, None),
])
def test_only_the_user_info_of_an_address_is_dropped(stored, listed):
    assert project_checks.public_source_url(stored) == listed


def _symbols(per_file):
    return [NS(id=n, name=f"s{n}", qualified_name=f"s{n}", symbol_type="function", file_path=path, line_number=1)
            for path, count in per_file for n in range(count)]


def _architecture(symbols):
    db = _RecordingDb([NS(id=7, name="app")], symbols, [])
    return asyncio.run(_service(db).analyze_architecture(7, workspace_id="ws-1"))


def test_the_architecture_lists_at_most_the_named_number_of_files():
    extra = 5
    files = [(f"pkg/m{n:04d}.py", 1) for n in range(project_checks.ARCHITECTURE_MAX_FILES + extra)]

    answer = _architecture(_symbols(files))

    assert len(answer["files"]) == project_checks.ARCHITECTURE_MAX_FILES
    assert answer["files_not_shown"] == extra and answer["total_files"] == len(files)


def test_the_architecture_lists_at_most_the_named_number_of_symbols():
    extra = 3
    answer = _architecture(_symbols([("pkg/big.py", project_checks.ARCHITECTURE_MAX_SYMBOLS + extra)]))

    assert len(answer["files"]["pkg/big.py"]) == project_checks.ARCHITECTURE_MAX_SYMBOLS
    assert answer["symbols_not_shown"] == extra and answer["files_not_shown"] == 0
