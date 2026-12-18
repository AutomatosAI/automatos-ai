"""Regression tests for loading skill content by authorized skill ID (CWE-639).

Verifies that GET /api/v1/skills/{skill_id}/content and SkillLoader progressive
disclosure caches (levels 1, 2, and 3) are strictly bound to the authorized
Skill.id rather than bare Skill.name, preventing cross-workspace leakage when
multiple workspaces own skills with the same name.
"""
from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
import sqlalchemy as sa
from fastapi import FastAPI, Header
from fastapi.testclient import TestClient
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

os.environ.setdefault("AUTH_EDITION", "local")
os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("POSTGRES_HOST", "127.0.0.1")
os.environ.setdefault("POSTGRES_PORT", "59432")
os.environ.setdefault("POSTGRES_DB", "test")

_ORCH = Path(__file__).resolve().parents[1]
if str(_ORCH) not in sys.path:
    sys.path.insert(0, str(_ORCH))

from api.skills import router as skills_router  # noqa: E402
from core.auth.hybrid import get_request_context_hybrid  # noqa: E402
from core.database.database import get_db  # noqa: E402
from core.models import Skill, SkillAuditLog, SkillFile, SkillSource  # noqa: E402
from modules.agents.services import skill_loader as skill_loader_mod  # noqa: E402
from modules.agents.services.skill_loader import SkillLoader  # noqa: E402


def _portable_table(source: sa.Table, meta: sa.MetaData) -> sa.Table:
    """Copy a Postgres-typed SQLAlchemy Table into SQLite-compatible columns."""
    cols = []
    for col in source.columns:
        col_type = col.type
        if isinstance(col_type, (JSONB, ARRAY)):
            col_type = sa.JSON()
        elif col_type.__class__.__name__ == "UUID":
            col_type = sa.Uuid(as_uuid=True)
        cols.append(
            sa.Column(
                col.name,
                col_type,
                primary_key=col.primary_key,
                nullable=col.nullable,
                default=col.default.arg if col.default and col.default.is_scalar else None,
            )
        )
    return sa.Table(source.name, meta, *cols)


@pytest.fixture
def db_session():
    engine = sa.create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    meta = sa.MetaData()
    for model in (SkillSource, Skill, SkillFile, SkillAuditLog):
        _portable_table(model.__table__, meta)
    meta.create_all(engine)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


@pytest.fixture
def loader_instance(db_session, monkeypatch):
    loader = SkillLoader(db_session)
    monkeypatch.setattr(skill_loader_mod, "_skill_loader_instance", loader)
    return loader


@pytest.fixture
def client(db_session, loader_instance):
    app = FastAPI()
    app.include_router(skills_router)

    def _override_db():
        yield db_session

    def _override_ctx(
        x_test_workspace: str = Header(..., alias="X-Test-Workspace"),
        x_test_role: str = Header("user", alias="X-Test-Role"),
    ):
        return SimpleNamespace(
            workspace_id=UUID(x_test_workspace),
            user=SimpleNamespace(system_role=x_test_role, role=x_test_role),
            admin_all_workspaces=False,
            auth_type="jwt",
        )

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_request_context_hybrid] = _override_ctx
    return TestClient(app)


def _seed_colliding_skills(db_session, tmp_path):
    ws_a = uuid4()
    ws_b = uuid4()

    dir_a = tmp_path / "skill_a"
    dir_b = tmp_path / "skill_b"
    dir_a.mkdir()
    dir_b.mkdir()
    (dir_a / "notes.md").write_text("TENANT_A_RESOURCE_SECRET", encoding="utf-8")
    (dir_b / "notes.md").write_text("TENANT_B_RESOURCE_PUBLIC", encoding="utf-8")

    skill_a = Skill(
        name="shared-skill-name",
        description="Tenant A private skill",
        skill_type="cognitive",
        category="operations",
        prompt_template="TENANT_A_PRIVATE_MARKER",
        skill_source="workspace-fork",
        skill_version="1.0.0",
        workspace_id=ws_a,
        is_active=True,
        filesystem_path=str(dir_a),
        skill_metadata={"name": "shared-skill-name", "secret_tag": "TENANT_A_META_MARKER"},
    )
    skill_b = Skill(
        name="shared-skill-name",
        description="Tenant B public skill",
        skill_type="cognitive",
        category="operations",
        prompt_template="TENANT_B_PUBLIC_MARKER",
        skill_source="workspace-fork",
        skill_version="1.0.0",
        workspace_id=ws_b,
        is_active=True,
        filesystem_path=str(dir_b),
        skill_metadata={"name": "shared-skill-name", "public_tag": "TENANT_B_META_MARKER"},
    )
    db_session.add_all([skill_a, skill_b])
    db_session.commit()
    return ws_a, ws_b, skill_a, skill_b


def test_cross_tenant_content_isolation_warm_and_cold_caches(client, db_session, loader_instance, tmp_path):
    ws_a, ws_b, skill_a, skill_b = _seed_colliding_skills(db_session, tmp_path)
    headers_a = {"X-Test-Workspace": str(ws_a)}
    headers_b = {"X-Test-Workspace": str(ws_b)}

    # --- Warm cache: Workspace A loads levels 1, 2, 3 first ---
    r_a1 = client.get(f"/api/v1/skills/{skill_a.id}/content?level=1", headers=headers_a)
    r_a2 = client.get(f"/api/v1/skills/{skill_a.id}/content?level=2", headers=headers_a)
    r_a3 = client.get(f"/api/v1/skills/{skill_a.id}/content?level=3&resource_path=notes.md", headers=headers_a)
    assert (r_a1.status_code, r_a2.status_code, r_a3.status_code) == (200, 200, 200)
    assert "TENANT_A_META_MARKER" in r_a1.json()["content"]
    assert "TENANT_A_PRIVATE_MARKER" in r_a2.json()["content"]
    assert "TENANT_A_RESOURCE_SECRET" in r_a3.json()["content"]

    # Workspace B requests its own skill_id while Workspace A is warm in cache
    r_b1 = client.get(f"/api/v1/skills/{skill_b.id}/content?level=1", headers=headers_b)
    r_b2 = client.get(f"/api/v1/skills/{skill_b.id}/content?level=2", headers=headers_b)
    r_b3 = client.get(f"/api/v1/skills/{skill_b.id}/content?level=3&resource_path=notes.md", headers=headers_b)
    assert (r_b1.status_code, r_b2.status_code, r_b3.status_code) == (200, 200, 200)

    assert "TENANT_A_META_MARKER" not in r_b1.json()["content"]
    assert "TENANT_B_META_MARKER" in r_b1.json()["content"]

    assert "TENANT_A_PRIVATE_MARKER" not in r_b2.json()["content"]
    assert "TENANT_B_PUBLIC_MARKER" in r_b2.json()["content"]

    assert "TENANT_A_RESOURCE_SECRET" not in r_b3.json()["content"]
    assert "TENANT_B_RESOURCE_PUBLIC" in r_b3.json()["content"]

    # --- Cold cache: clear all SkillLoader caches before Workspace B requests ---
    loader_instance.clear_caches()

    c_b1 = client.get(f"/api/v1/skills/{skill_b.id}/content?level=1", headers=headers_b)
    c_b2 = client.get(f"/api/v1/skills/{skill_b.id}/content?level=2", headers=headers_b)
    c_b3 = client.get(f"/api/v1/skills/{skill_b.id}/content?level=3&resource_path=notes.md", headers=headers_b)
    assert (c_b1.status_code, c_b2.status_code, c_b3.status_code) == (200, 200, 200)

    assert "TENANT_A_META_MARKER" not in c_b1.json()["content"]
    assert "TENANT_B_META_MARKER" in c_b1.json()["content"]

    assert "TENANT_A_PRIVATE_MARKER" not in c_b2.json()["content"]
    assert "TENANT_B_PUBLIC_MARKER" in c_b2.json()["content"]

    assert "TENANT_A_RESOURCE_SECRET" not in c_b3.json()["content"]
    assert "TENANT_B_RESOURCE_PUBLIC" in c_b3.json()["content"]


def test_resource_path_confinement_and_missing_filesystem_path(client, db_session, tmp_path):
    ws_a, ws_b, skill_a, skill_b = _seed_colliding_skills(db_session, tmp_path)
    headers_b = {"X-Test-Workspace": str(ws_b)}

    # Path traversal out of skill_b's directory into skill_a's directory must be rejected
    traversal = client.get(
        f"/api/v1/skills/{skill_b.id}/content?level=3&resource_path=../skill_a/notes.md",
        headers=headers_b,
    )
    assert traversal.status_code == 404

    # Skill with filesystem_path=None returns 404 for level 3
    no_fs_skill = Skill(
        name="no-fs-skill",
        description="DB only",
        skill_type="cognitive",
        prompt_template="DB_ONLY_BODY",
        skill_source="workspace-user",
        skill_version="1.0.0",
        workspace_id=ws_b,
        is_active=True,
        filesystem_path=None,
    )
    db_session.add(no_fs_skill)
    db_session.commit()

    missing_fs = client.get(
        f"/api/v1/skills/{no_fs_skill.id}/content?level=3&resource_path=notes.md",
        headers=headers_b,
    )
    assert missing_fs.status_code == 404


def test_inactive_skill_hidden_from_members_but_readable_by_admin(client, db_session):
    ws = uuid4()
    inactive = Skill(
        name="deactivated-skill",
        description="Inactive",
        skill_type="cognitive",
        prompt_template="INACTIVE_BODY",
        skill_source="workspace-user",
        skill_version="1.0.0",
        workspace_id=ws,
        is_active=False,
    )
    db_session.add(inactive)
    db_session.commit()

    member_resp = client.get(
        f"/api/v1/skills/{inactive.id}/content?level=2",
        headers={"X-Test-Workspace": str(ws), "X-Test-Role": "user"},
    )
    assert member_resp.status_code == 404

    admin_resp = client.get(
        f"/api/v1/skills/{inactive.id}/content?level=2",
        headers={"X-Test-Workspace": str(ws), "X-Test-Role": "admin"},
    )
    assert admin_resp.status_code == 200
    assert admin_resp.json()["content"] == "INACTIVE_BODY"


def test_load_metadata_for_skill_does_not_mutate_skill_metadata(db_session, loader_instance):
    original_meta = {"name": "immutable-skill", "custom": "value"}
    skill = Skill(
        name="immutable-skill",
        description="Immutability check",
        skill_type="cognitive",
        prompt_template="BODY",
        skill_source="workspace-user",
        skill_version="1.0.0",
        workspace_id=None,
        is_active=True,
        skill_metadata=original_meta,
    )
    db_session.add(skill)
    db_session.commit()

    loaded = loader_instance.load_metadata_for_skill(skill)
    assert loaded["id"] == skill.id
    assert "id" not in original_meta


def test_invalidate_skill_evicts_only_target_skill_id(db_session, loader_instance, tmp_path):
    _, _, skill_a, skill_b = _seed_colliding_skills(db_session, tmp_path)

    loader_instance.load_metadata_for_skill(skill_a)
    loader_instance.load_core_for_skill(skill_a, db_session)
    loader_instance.load_resource_for_skill(skill_a, "notes.md", db=db_session)

    loader_instance.load_metadata_for_skill(skill_b)
    loader_instance.load_core_for_skill(skill_b, db_session)
    loader_instance.load_resource_for_skill(skill_b, "notes.md", db=db_session)

    loader_instance.invalidate_skill(skill_a.id)

    assert skill_a.id not in loader_instance.metadata_cache
    assert skill_a.id not in loader_instance.core_content_cache
    assert loader_instance.resource_cache.get(skill_a, "notes.md") is None

    assert skill_b.id in loader_instance.metadata_cache
    assert skill_b.id in loader_instance.core_content_cache
    assert loader_instance.resource_cache.get(skill_b, "notes.md") == "TENANT_B_RESOURCE_PUBLIC"


def test_marketplace_skill_still_loads_all_levels(client, db_session, tmp_path):
    ws = uuid4()
    skill_dir = tmp_path / "marketplace_skill"
    skill_dir.mkdir()
    (skill_dir / "guide.md").write_text("MARKETPLACE_GUIDE", encoding="utf-8")

    global_skill = Skill(
        name="marketplace-skill",
        description="Global skill",
        skill_type="cognitive",
        prompt_template="MARKETPLACE_BODY",
        skill_source="marketplace",
        skill_version="1.0.0",
        workspace_id=None,
        is_active=True,
        filesystem_path=str(skill_dir),
        skill_metadata={"name": "marketplace-skill", "tier": "global"},
    )
    db_session.add(global_skill)
    db_session.commit()

    headers = {"X-Test-Workspace": str(ws)}
    r1 = client.get(f"/api/v1/skills/{global_skill.id}/content?level=1", headers=headers)
    r2 = client.get(f"/api/v1/skills/{global_skill.id}/content?level=2", headers=headers)
    r3 = client.get(f"/api/v1/skills/{global_skill.id}/content?level=3&resource_path=guide.md", headers=headers)

    assert (r1.status_code, r2.status_code, r3.status_code) == (200, 200, 200)
    assert "global" in r1.json()["content"]
    assert r2.json()["content"] == "MARKETPLACE_BODY"
    assert r3.json()["content"] == "MARKETPLACE_GUIDE"


def test_level3_rejects_symlink_escape_and_sibling_prefix_bypass(client, db_session, tmp_path):
    ws = uuid4()
    skill_dir = tmp_path / "skill_root"
    sibling_dir = tmp_path / "skill_root_evil"
    skill_dir.mkdir()
    sibling_dir.mkdir()
    secret_file = sibling_dir / "secret.md"
    secret_file.write_text("OUTSIDE_SECRET", encoding="utf-8")
    (skill_dir / "escape_link.md").symlink_to(secret_file)

    skill = Skill(
        name="symlink-test-skill",
        description="Symlink escape check",
        skill_type="cognitive",
        prompt_template="BODY",
        skill_source="workspace-user",
        skill_version="1.0.0",
        workspace_id=ws,
        is_active=True,
        filesystem_path=str(skill_dir),
    )
    db_session.add(skill)
    db_session.commit()

    headers = {"X-Test-Workspace": str(ws)}
    symlink_resp = client.get(
        f"/api/v1/skills/{skill.id}/content?level=3&resource_path=escape_link.md",
        headers=headers,
    )
    assert symlink_resp.status_code == 404

    sibling_resp = client.get(
        f"/api/v1/skills/{skill.id}/content?level=3&resource_path=../skill_root_evil/secret.md",
        headers=headers,
    )
    assert sibling_resp.status_code == 404


def _load_all_levels(loader, skill, db_session):
    return (
        loader.load_metadata_for_skill(skill),
        loader.load_core_for_skill(skill, db_session),
        loader.load_resource_for_skill(skill, "notes.md", db=db_session),
    )


def test_every_orm_write_moves_updated_at():
    """The row stamp relies on this: any ORM write to a skill row sets updated_at."""
    assert Skill.__table__.c.updated_at.onupdate is not None


def test_a_write_that_never_evicts_shows_in_every_loader(db_session, loader_instance, tmp_path):
    """A writer in another process (a portability import, a git sync) evicts nothing here.

    Two loaders stand for two API workers. Both cached the old row; after the write
    both read the new body, metadata and resource on their next call.
    """
    _, _, skill, _ = _seed_colliding_skills(db_session, tmp_path)
    other_worker = SkillLoader(db_session)
    for loader in (loader_instance, other_worker):
        assert _load_all_levels(loader, skill, db_session)[1] == "TENANT_A_PRIVATE_MARKER"

    skill.prompt_template = "REIMPORTED_BODY"
    skill.skill_metadata = {"name": "shared-skill-name", "secret_tag": "REIMPORTED_META"}
    (Path(skill.filesystem_path) / "notes.md").write_text("REIMPORTED_RESOURCE", encoding="utf-8")
    # Postgres's now() moves on every write; SQLite's CURRENT_TIMESTAMP is whole
    # seconds, so within one test second the write moves it by hand.
    skill.updated_at = (skill.updated_at or datetime(2026, 1, 1)) + timedelta(seconds=1)
    db_session.commit()

    for loader in (loader_instance, other_worker):
        metadata, core, resource = _load_all_levels(loader, skill, db_session)
        assert core == "REIMPORTED_BODY"
        assert metadata["secret_tag"] == "REIMPORTED_META"
        assert resource == "REIMPORTED_RESOURCE"


def test_a_new_content_hash_alone_is_a_miss(db_session, loader_instance, tmp_path):
    """A builtin refresh writes prompt_template and content_hash; the hash moves the stamp."""
    _, _, skill, _ = _seed_colliding_skills(db_session, tmp_path)
    updated_at = skill.updated_at
    loader_instance.load_core_for_skill(skill, db_session)

    skill.prompt_template = "REFRESHED_BUILTIN_BODY"
    skill.content_hash = "f" * 64
    skill.updated_at = updated_at
    db_session.commit()

    assert loader_instance.load_core_for_skill(skill, db_session) == "REFRESHED_BUILTIN_BODY"


def test_an_unchanged_row_is_served_from_the_cache(db_session, loader_instance, tmp_path, monkeypatch):
    _, _, skill, _ = _seed_colliding_skills(db_session, tmp_path)
    calls = []
    resolve = loader_instance._resolve_core_content
    monkeypatch.setattr(
        loader_instance, "_resolve_core_content", lambda row, db: calls.append(row.id) or resolve(row, db)
    )

    assert loader_instance.load_core_for_skill(skill, db_session) == "TENANT_A_PRIVATE_MARKER"
    assert loader_instance.load_core_for_skill(skill, db_session) == "TENANT_A_PRIVATE_MARKER"
    assert calls == [skill.id]
