"""PRD-287 Wave 2 (US-205, R12): the release names a suggested model, and a system admin changes it.

* The seed (``core/seeds/seed_suggested_models.py``, through ``core.llm.suggested_models.seed_one``) marks
  the model this release names where its provider has no suggested model, keeps an admin's choice that is
  still active, and replaces one that is no longer active. It marks only a row the catalogue holds, and moves a mark an earlier release set. Each name it
  carries is one the PRD's D18 row names. The boot leader runs it after the lock's catalogue section.
* ``PUT`` and ``DELETE /api/models/suggested/{provider}`` are for a system admin only: a workspace owner who
  is not one is refused. ``DELETE`` answers the model suggested after it (the release's, or none). A refusal answers with its status and a plain sentence; the body is validated.
* A model row the catalogue sends carries ``is_suggested`` beside ``is_default``.

Real Postgres (CI) for the seed's rows; the routes run on a test client with the rule stubbed.
"""
from __future__ import annotations

import inspect
import json
import uuid
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest
from sqlalchemy import text

from core.llm import suggested_models as suggested
from core.models.core import LLMModel
from core.seeds import seed_suggested_models as seed

ORCH = Path(__file__).resolve().parents[1]
PRD = ORCH.parent / "docs" / "PRDS" / "PRD-287-MODELS-IN-ONE-PLACE.md"
PATH = "/api/models/suggested/{provider}"


# ── the seed, on Postgres (CI) ──────────────────────────────────────────────


def _name() -> str:
    return f"prd287-w2-{uuid.uuid4().hex[:10]}"


def _unmark(db, provider: str) -> None:
    db.execute(text("UPDATE llm_models SET is_suggested = false WHERE serving_provider = :p"), {"p": provider})


def _row(db, provider: str, model_id: str, status: str = "active") -> LLMModel:
    row = LLMModel(provider=provider, serving_provider=provider, model_id=model_id, display_name=model_id,
                   context_window=1000, max_output_tokens=100, status=status)
    db.add(row)
    db.flush()
    return row


def _marked(db, provider: str) -> list:
    return list(db.execute(text("SELECT model_id FROM llm_models WHERE serving_provider = :p AND is_suggested"),
                           {"p": provider}).scalars())


def test_the_seed_marks_the_release_model_where_the_provider_has_none(db_session):
    _unmark(db_session, "openai")
    named = _row(db_session, "openai", _name())

    assert suggested.seed_one(db_session, "openai", named.model_id) == suggested.SET
    assert _marked(db_session, "openai") == [named.model_id]


def test_the_seed_keeps_an_admins_choice_that_is_still_active(db_session):
    _unmark(db_session, "openai")
    admins, named = _row(db_session, "openai", _name()), _row(db_session, "openai", _name())
    suggested.mark_suggested(db_session, admins)

    assert suggested.seed_one(db_session, "openai", named.model_id) == suggested.KEPT
    assert _marked(db_session, "openai") == [admins.model_id]


def test_the_seed_replaces_a_suggested_model_that_was_retired(db_session):
    _unmark(db_session, "openai")
    retired, named = _row(db_session, "openai", _name()), _row(db_session, "openai", _name())
    suggested.mark_suggested(db_session, retired)
    retired.status = "deprecated"  # its provider stopped listing it
    db_session.flush()

    assert suggested.seed_one(db_session, "openai", named.model_id) == suggested.SET
    assert _marked(db_session, "openai") == [named.model_id]


def test_the_seed_marks_nothing_the_catalogue_does_not_hold_active(db_session):
    _unmark(db_session, "google")
    retired = _row(db_session, "google", _name(), status="deprecated")

    assert suggested.seed_one(db_session, "google", _name()) == suggested.NOT_IN_CATALOGUE
    assert suggested.seed_one(db_session, "google", retired.model_id) == suggested.NOT_IN_CATALOGUE
    assert _marked(db_session, "google") == []
    assert db_session.query(LLMModel).filter(LLMModel.model_id == retired.model_id).count() == 1  # no row added


def test_the_seed_counts_each_providers_outcome(db_session, monkeypatch):
    for provider in ("openai", "google", "openrouter"):
        _unmark(db_session, provider)
    openai_named, google_kept = _row(db_session, "openai", _name()), _row(db_session, "google", _name())
    suggested.mark_suggested(db_session, google_kept)
    monkeypatch.setattr(suggested, "RELEASE_SUGGESTED_MODELS", (
        ("openai", openai_named.model_id), ("google", _name()), ("openrouter", _name())))

    assert seed.seed_suggested_models(db_session) == {
        suggested.SET: 1, suggested.KEPT: 1, suggested.NOT_IN_CATALOGUE: 1}
    assert _marked(db_session, "openai") == [openai_named.model_id]
    assert _marked(db_session, "google") == [google_kept.model_id]


# ── where the release's names come from ─────────────────────────────────────

D18_NAMES = {
    "anthropic": "claude-sonnet-5-5",
    "openai": "gpt-6.2-sol",
    "google": "gemini-4-hydrogen",
    "deepseek": "deepseek-v4.1-flash",
    "grok": "grok-4.7",
    "openrouter": "anthropic/claude-sonnet-5.5",
    "nvidia": "nvidia/nemotron-3-ultra-550b-a55b",
}


def test_every_name_the_release_carries_is_one_the_owner_named_in_d18():
    named = dict(suggested.RELEASE_SUGGESTED_MODELS)
    assert len(named) == len(suggested.RELEASE_SUGGESTED_MODELS), "one name for each provider"
    assert named == D18_NAMES
    (d18_row,) = [line for line in PRD.read_text(encoding="utf-8").splitlines() if line.startswith("| D18 |")]
    for model_id in named.values():
        assert f"`{model_id}`" in d18_row, f"the PRD's D18 row names {model_id}"
    assert suggested.EARLIER_RELEASE_NAMES == {}, "no release before this one named any"


def test_a_later_release_moves_the_mark_an_earlier_release_set(db_session, monkeypatch):
    _unmark(db_session, "openai")
    earlier, named = _row(db_session, "openai", _name()), _row(db_session, "openai", _name())
    suggested.mark_suggested(db_session, earlier)
    monkeypatch.setattr(suggested, "EARLIER_RELEASE_NAMES", {"openai": (earlier.model_id,)})

    assert suggested.seed_one(db_session, "openai", named.model_id) == suggested.SET
    assert _marked(db_session, "openai") == [named.model_id]


def test_an_earlier_releases_mark_stays_until_the_new_name_is_in_the_catalogue(db_session, monkeypatch):
    _unmark(db_session, "openai")
    earlier = _row(db_session, "openai", _name())
    suggested.mark_suggested(db_session, earlier)
    monkeypatch.setattr(suggested, "EARLIER_RELEASE_NAMES", {"openai": (earlier.model_id,)})

    assert suggested.seed_one(db_session, "openai", _name()) == suggested.KEPT
    assert _marked(db_session, "openai") == [earlier.model_id]


def test_an_admins_choice_is_kept_whatever_earlier_releases_named(db_session, monkeypatch):
    _unmark(db_session, "openai")
    admins, named = _row(db_session, "openai", _name()), _row(db_session, "openai", _name())
    suggested.mark_suggested(db_session, admins)
    monkeypatch.setattr(suggested, "EARLIER_RELEASE_NAMES", {"openai": (_name(),)})

    assert suggested.seed_one(db_session, "openai", named.model_id) == suggested.KEPT
    assert _marked(db_session, "openai") == [admins.model_id]


def test_every_provider_the_release_names_is_a_chat_provider():
    for provider, _model_id in suggested.RELEASE_SUGGESTED_MODELS:
        assert suggested.provider_slug(provider) == provider


def test_the_boot_leader_seeds_them_after_the_locks_catalogue(monkeypatch):
    from core.seeds import fingerprint, leader_stage

    names = [name for name, _section in leader_stage.SECTIONS]
    assert names.index("Bedrock model catalog") < names.index("Suggested models")
    assert "core/llm/suggested_models.py" in fingerprint.INPUT_FILES
    seen = []

    class _Session:
        def __enter__(self):
            return "db"

        def __exit__(self, *_exc):
            return False

    monkeypatch.setattr("core.database.database.get_db_session", lambda: _Session())
    monkeypatch.setattr(seed, "seed_suggested_models", lambda db: seen.append(db))
    leader_stage._seed_suggested_models()
    assert seen == ["db"]


# ── the routes ──────────────────────────────────────────────────────────────


def _db_where_the_caller_owns_the_workspace() -> MagicMock:
    db = MagicMock()

    def execute(stmt, params=None):
        result = MagicMock()
        result.fetchone.return_value = ("owner",) if "SELECT wm.role" in str(stmt) else None
        return result

    db.execute.side_effect = execute
    return db


def _client(system_role: str):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from api import suggested_models as route
    from core.auth.dependencies import RequestContext, UserContext
    from core.auth.hybrid import get_request_context_hybrid
    from core.database.database import get_db

    app = FastAPI()
    app.include_router(route.router)
    user = UserContext(id=f"u-{system_role}", email=f"{system_role}@example.test", system_role=system_role,
                       clerk_user_id=f"clerk_{system_role}")
    app.dependency_overrides[get_request_context_hybrid] = lambda: RequestContext(
        workspace_id=uuid.uuid4(), user=user, auth_type="clerk")
    db = _db_where_the_caller_owns_the_workspace()

    def session():
        yield db

    app.dependency_overrides[get_db] = session
    return TestClient(app, raise_server_exceptions=False)


@pytest.fixture
def changes(monkeypatch):
    """The rule stubbed: what each route asked of it."""
    asked = []

    def set_suggested(db, provider, model_id):
        asked.append(("set", provider, model_id))
        return NS(serving_provider="openai", model_id=model_id, display_name="Mini")

    def clear_provider_suggested(db, provider):
        asked.append(("clear", provider))
        return NS(serving_provider="openai", model_id="release-made-up", display_name="Release")

    monkeypatch.setattr(suggested, "set_suggested", set_suggested)
    monkeypatch.setattr(suggested, "clear_provider_suggested", clear_provider_suggested)
    return asked


def test_a_workspace_owner_who_is_not_a_system_admin_is_refused(changes):
    client = _client("user")
    assert client.put(PATH.format(provider="openai"), json={"model_id": "m"}).status_code == 403
    assert client.delete(PATH.format(provider="openai")).status_code == 403
    assert changes == []  # nothing reached the rule


@pytest.mark.parametrize("system_role", ["admin", "super_admin"])
def test_a_system_admin_sets_and_clears(changes, system_role):
    client = _client(system_role)

    put = client.put(PATH.format(provider="OpenAI"), json={"model_id": "  gpt-made-up  "})
    assert put.status_code == 200, put.text
    assert put.json() == {"provider": "openai", "model_id": "gpt-made-up", "display_name": "Mini"}

    cleared = client.delete(PATH.format(provider="openai"))
    assert cleared.status_code == 200, cleared.text
    assert cleared.json() == {"provider": "openai", "model_id": "release-made-up", "display_name": "Release"}
    assert changes == [("set", "OpenAI", "gpt-made-up"), ("clear", "openai")]


def test_a_clear_where_the_release_has_no_active_name_answers_none(monkeypatch):
    monkeypatch.setattr(suggested, "clear_provider_suggested", lambda db, provider: None)
    cleared = _client("admin").delete(PATH.format(provider="DeepSeek"))
    assert cleared.status_code == 200, cleared.text
    assert cleared.json() == {"provider": "deepseek", "model_id": None, "display_name": None}


@pytest.mark.parametrize("reason,status_code", [
    (suggested.UNKNOWN_PROVIDER, 404), (suggested.NOT_ACTIVE, 422),
    (suggested.LOCKED, 409), (suggested.CHANGED_MEANWHILE, 409),
])
def test_a_refusal_answers_with_its_status_and_its_sentence(monkeypatch, reason, status_code):
    def refuse(*_args):
        raise suggested.SuggestedModelRefused("A plain sentence.", reason)

    monkeypatch.setattr(suggested, "set_suggested", refuse)
    monkeypatch.setattr(suggested, "clear_provider_suggested", refuse)
    client = _client("admin")
    for answer in (client.put(PATH.format(provider="openai"), json={"model_id": "m"}),
                   client.delete(PATH.format(provider="openai"))):
        assert (answer.status_code, answer.json()["detail"]) == (status_code, "A plain sentence.")


@pytest.mark.parametrize("body", [{}, {"model_id": ""}, {"model_id": "   "}, {"model_id": "m", "extra": 1},
                                  {"model_id": "x" * 256}])
def test_the_body_is_validated(changes, body):
    answer = _client("admin").put(PATH.format(provider="openai"), json=body)
    assert answer.status_code == 422, answer.text
    assert changes == []


def test_the_routes_are_plain_functions_and_in_the_route_manifest():
    from api import suggested_models as route

    assert not inspect.iscoroutinefunction(route.set_suggested_model)
    assert not inspect.iscoroutinefunction(route.clear_suggested_model)
    manifest = json.loads((ORCH / "reports" / "route-manifest.json").read_text(encoding="utf-8"))
    pairs = {(r["method"], r["path"]) for r in manifest["routes"]}
    assert {("PUT", PATH), ("DELETE", PATH)} <= pairs
    assert manifest["route_count"] == len(manifest["routes"])


# ── a model row carries the mark ────────────────────────────────────────────


def _route_row(**fields):
    base = dict(
        id=1, provider="openai", serving_provider="openai", model_id="gpt-made-up", display_name="Made up",
        model_family="gpt", description="d", context_window=1000, max_output_tokens=100,
        input_cost_per_1k_tokens=0.001, output_cost_per_1k_tokens=0.002, capabilities={}, recommended_for=[],
        supports_functions=True, supports_vision=False, supports_streaming=True, status="active",
        sourcing="direct", category=None, tags=[], is_featured=False, is_default=False, is_suggested=False,
        requires_plan=None, install_count=0,
    )
    return NS(**{**base, **fields})


def test_a_model_row_says_whether_it_is_its_providers_suggested_model():
    from api.llm_marketplace import _model_to_out

    assert _model_to_out(_route_row(is_suggested=True)).is_suggested is True
    assert _model_to_out(_route_row(is_suggested=False)).is_suggested is False
    assert _model_to_out(_route_row(is_suggested=None)).is_suggested is False  # a NULL reads as not suggested
    assert _model_to_out(_route_row(is_default=True, is_suggested=False)).is_default is True  # kept apart
