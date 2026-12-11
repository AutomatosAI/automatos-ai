"""#1059 — Credential handlers must re-raise ``HTTPException`` instead of turning 404 into 500.

``update_credential``, ``delete_credential``, and ``test_credential`` raised
``HTTPException(status_code=404)`` (both for missing credentials and in
``_check_credential_workspace``) inside ``try`` blocks whose handlers lacked
``except HTTPException: raise``, so ``except Exception`` caught them and
returned ``500 Internal server error``.

Pure: the router is mounted on a bare app with its dependencies overridden,
no DB.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

_ORCH = Path(__file__).resolve().parents[1]
if str(_ORCH) not in sys.path:
    sys.path.insert(0, str(_ORCH))

os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("POSTGRES_HOST", "127.0.0.1")
os.environ.setdefault("POSTGRES_PORT", "59432")
os.environ.setdefault("POSTGRES_DB", "test")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from api import credentials as credentials_api  # noqa: E402
from core.credentials.service import (  # noqa: E402
    CredentialNotFoundError,
    CredentialValidationError,
)
from core.database.database import get_db  # noqa: E402


def _client(credential, *, store: MagicMock | None = None) -> TestClient:
    app = FastAPI()
    app.include_router(credentials_api.router)
    ctx = SimpleNamespace(
        workspace_id="ws-1",
        auth_type="anonymous",
        user=SimpleNamespace(id="user-1", system_role="user"),
    )
    mock_store = store if store is not None else MagicMock()
    mock_store.get_credential.return_value = credential
    db = MagicMock()
    app.dependency_overrides[credentials_api.get_request_context_hybrid] = lambda: ctx
    app.dependency_overrides[credentials_api.get_credential_store] = lambda: mock_store
    app.dependency_overrides[get_db] = lambda: db
    return TestClient(app)


def _store_raising(exc: Exception) -> MagicMock:
    store = MagicMock()
    store.update_credential.side_effect = exc
    store.delete_credential.side_effect = exc
    store.test_credential = AsyncMock(side_effect=exc)
    return store


_ENDPOINT_CASES = [
    ("PUT", "/api/credentials/42", {"json": {"name": "renamed"}}),
    ("DELETE", "/api/credentials/42", {}),
    ("POST", "/api/credentials/42/test", {}),
]


@pytest.mark.parametrize(
    ("method", "path", "kwargs"),
    [
        ("PUT", "/api/credentials/999", {"json": {"name": "renamed"}}),
        ("DELETE", "/api/credentials/999", {}),
        ("POST", "/api/credentials/999/test", {}),
    ],
)
def test_missing_credential_returns_404_not_500(method: str, path: str, kwargs: dict):
    response = _client(None).request(method, path, **kwargs)
    assert response.status_code == 404
    assert response.json()["detail"] == "Credential not found"


@pytest.mark.parametrize("foreign_workspace_id", ["ws-other", None])
@pytest.mark.parametrize(("method", "path", "kwargs"), _ENDPOINT_CASES)
def test_inaccessible_workspace_credential_returns_404_not_500(
    foreign_workspace_id,
    method: str,
    path: str,
    kwargs: dict,
):
    cred = SimpleNamespace(id=42, workspace_id=foreign_workspace_id)
    response = _client(cred).request(method, path, **kwargs)
    assert response.status_code == 404
    assert response.json()["detail"] == "Credential not found"


@pytest.mark.parametrize(("method", "path", "kwargs"), _ENDPOINT_CASES)
def test_store_not_found_error_returns_404(method: str, path: str, kwargs: dict):
    cred = SimpleNamespace(id=42, workspace_id="ws-1")
    store = _store_raising(CredentialNotFoundError("missing in store"))
    response = _client(cred, store=store).request(method, path, **kwargs)
    assert response.status_code == 404
    assert response.json()["detail"] == "Credential not found"


def test_update_credential_validation_error_returns_400():
    cred = SimpleNamespace(id=42, workspace_id="ws-1")
    store = _store_raising(CredentialValidationError("invalid field"))
    response = _client(cred, store=store).put(
        "/api/credentials/42", json={"name": "renamed"}
    )
    assert response.status_code == 400
    assert response.json()["detail"] == "Credential validation failed"


@pytest.mark.parametrize(("method", "path", "kwargs"), _ENDPOINT_CASES)
def test_unexpected_store_error_returns_500_without_leaking_details(
    method: str,
    path: str,
    kwargs: dict,
):
    cred = SimpleNamespace(id=42, workspace_id="ws-1")
    store = _store_raising(RuntimeError("boom"))
    response = _client(cred, store=store).request(method, path, **kwargs)
    assert response.status_code == 500
    assert response.json()["detail"] == "Internal server error"
