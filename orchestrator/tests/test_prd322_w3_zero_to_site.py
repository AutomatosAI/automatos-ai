"""PRD-322 Wave 3 (US-301..US-304) — Zero-to-Site PDLC Profile & Conversational Chain tests."""
from __future__ import annotations

import asyncio
import dataclasses
import json
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from core import editions
from core.models.composio import ComposioConnection, ComposioEntity
from core.models.core import User, UserApiKey
from core.models.credentials import Credential, CredentialType
from core.models.pdlc_approvals import PdlcApprovalSetting
from core.models.pdlc_apps import PdlcApp
from core.models.workflow_definitions import WorkflowDefinition, WorkflowDraft, WorkflowRun
from core.models.workspaces import Workspace
from core.workspaces.models import WorkspaceMember
from consumers.chatbot.turn_parts import turn_parts
from modules.tools.discovery.card_question import platform_question
from modules.tools.discovery.handlers_zero_to_site import bootstrap_site_pdlc, check_site_setup
from modules.tools.discovery.owner_only import OWNER_ONLY_ACTIONS, is_owner_only
from services import ticket_pr_merge
from services.auto_model_move import CODE_CAN_RUN, move_auto_after_key
from services.deploy_targets.firebase_hosting import LivePromoteResult, PreviewDeployResult
from services.onboarding.goal_prerequisites import check_goal_prerequisites
from services.pdlc import deploy_checks, site_checks, workflow_sandbox
from services.pdlc.app_yaml import AppYamlError, parse_app_yaml
from services.pdlc.detect import detect_app_from_files
from services.pdlc.zero_to_site import (
    ZeroToSiteError,
    bootstrap_zero_to_site_pdlc,
    draft_site_workflow_yaml,
)
from services.sandbox.protocol import SandboxPolicyError
from services.workflow_engine.checks import github as gh_checks
from services.workflow_engine.checks.base import Call, CheckFailed

pytest_plugins = ("tests.helpers_prd320",)

BASE_SHA = "1" * 40
DRAFT_SHA = "2" * 40
MERGE_SHA = "3" * 40
VERSION_NAME = "sites/ddef-demo/versions/v9876543210"
PREVIEW_URL = "https://ddef-demo--preview-abc123.web.app"
LIVE_URL = "https://ddef-demo.web.app"


def _seed_firebase_cred(db, workspace_id, *, name="Firebase Free", active=True, status="valid"):
    ctype = db.query(CredentialType).filter(CredentialType.name == "google_firebase_hosting").first()
    if ctype is None:
        ctype = CredentialType(
            name="google_firebase_hosting",
            display_name="Google Firebase Hosting",
            category="deploy",
            schema_definition={},
        )
        db.add(ctype)
        db.flush()
    cred = Credential(
        workspace_id=workspace_id,
        credential_type_id=ctype.id,
        name=name,
        encrypted_data="enc-placeholder",
        is_active=active,
        test_status=status,
    )
    db.add(cred)
    db.flush()
    return cred


def _seed_github_composio(db, workspace_id):
    entity = db.query(ComposioEntity).filter(ComposioEntity.workspace_id == workspace_id).first()
    if entity is None:
        entity = ComposioEntity(workspace_id=workspace_id, composio_entity_id=f"ws-{workspace_id}")
        db.add(entity)
        db.flush()
    conn = ComposioConnection(
        entity_id=entity.id,
        app_name="GITHUB",
        alias="default",
        status="active",
    )
    db.add(conn)
    db.flush()
    return conn


def _make_solo_workspace(db):
    uid_suffix = uuid.uuid4().hex[:8]
    owner = User(username=f"solo-{uid_suffix}", email=f"solo-{uid_suffix}@example.com", name="Solo Owner", is_active=True)
    db.add(owner)
    db.flush()
    ws = Workspace(id=uuid.uuid4(), name=f"Solo WS {uid_suffix}", slug=f"solo-{uid_suffix}", owner_id=owner.id)
    db.add(ws)
    db.flush()
    db.add(WorkspaceMember(workspace_id=ws.id, user_id=owner.id, role="owner", is_active=True))
    db.commit()
    return ws, owner


class _FakeSiteGitHub:
    """In-memory GitHub executor for Zero-to-Site bootstrap & draft-site-to-deploy runs."""

    def __init__(self, *, has_base_app_yaml: bool = False):
        self.created_repos = []
        self.created_refs = []
        self.committed_files = []
        self.merges = []
        self.has_base_app_yaml = has_base_app_yaml
        self.branch_heads = {"main": BASE_SHA}
        self.pr = None

    async def execute(self, *, action, params, **_):
        handlers = {
            "GITHUB_CREATE_A_REPOSITORY_FOR_THE_AUTHENTICATED_USER": self._create_repo,
            "GITHUB_CREATE_AN_ORGANIZATION_REPOSITORY": self._create_repo,
            "GITHUB_GET_A_REPOSITORY": lambda a, p: self._ok({"full_name": f"{p['owner']}/{p['repo']}", "default_branch": "main"}),
            "GITHUB_GET_A_BRANCH": self._get_branch,
            "GITHUB_CREATE_A_REFERENCE": self._create_ref,
            "GITHUB_GET_REPOSITORY_CONTENT": self._get_content,
            "GITHUB_CREATE_OR_UPDATE_FILE_CONTENTS": self._put_file,
            "GITHUB_LIST_PULL_REQUESTS": lambda a, p: self._ok({"items": [self.pr] if self.pr else []}),
            "GITHUB_CREATE_A_PULL_REQUEST": self._create_pr,
            "GITHUB_GET_A_PULL_REQUEST": lambda a, p: self._ok(self.pr),
            "GITHUB_MARK_PR_READY_FOR_REVIEW": self._mark_ready,
            ticket_pr_merge.MERGE_PULL_REQUEST: self._merge_pr,
        }
        fn = handlers.get(action)
        return fn(action, params) if fn else {"success": False, "error": f"Unhandled fake action {action}"}

    def _create_repo(self, action, params):
        self.created_repos.append((action, dict(params)))
        owner = params.get("org") or "daarthur"
        full = f"{owner}/{params['name']}"
        return self._ok({"full_name": full, "default_branch": "main", "private": True, "html_url": f"https://github.com/{full}"})

    def _get_branch(self, _a, params):
        br = params["branch"]
        if br not in self.branch_heads:
            return {"success": False, "status_code": 404, "error": "Branch not found"}
        return self._ok({"name": br, "commit": {"sha": self.branch_heads[br]}})

    def _create_ref(self, _a, params):
        self.created_refs.append(dict(params))
        br = str(params["ref"]).removeprefix("refs/heads/")
        self.branch_heads[br] = str(params["sha"])
        return self._ok({"ref": params["ref"], "object": {"sha": params["sha"]}})

    def _get_content(self, _a, params):
        if params.get("ref") == "main" and params.get("path") == ".automatos/app.yaml" and self.has_base_app_yaml:
            return self._ok({"sha": "f" * 40, "path": ".automatos/app.yaml"})
        return {"success": False, "status_code": 404, "error": "Not Found"}

    def _put_file(self, _a, params):
        self.committed_files.append(dict(params))
        self.branch_heads[params["branch"]] = DRAFT_SHA
        return self._ok({"commit": {"sha": DRAFT_SHA}, "content": {"path": params["path"]}})

    def _create_pr(self, _a, params):
        full = f"{params['owner']}/{params['repo']}"
        self.pr = {
            "number": 17, "html_url": f"https://github.com/{full}/pull/17", "node_id": "PR_kwDO17",
            "state": "open", "draft": True, "merged": False, "mergeable": True,
            "head": {"ref": params["head"], "sha": DRAFT_SHA, "repo": {"full_name": full}},
            "base": {"ref": params["base"], "repo": {"full_name": full}},
        }
        return self._ok(self.pr)

    def _mark_ready(self, _a, _p):
        if self.pr:
            self.pr["draft"] = False
        return self._ok({"markPullRequestReadyForReview": {"pullRequest": {"id": "PR_kwDO17", "isDraft": False}}})

    def _merge_pr(self, _a, params):
        self.merges.append(dict(params))
        if self.pr:
            self.pr.update(merged=True, state="closed", merge_commit_sha=MERGE_SHA)
        return self._ok({"merged": True, "sha": MERGE_SHA})

    @staticmethod
    def _ok(payload):
        return {"success": True, "data": {"data": payload, "successful": True, "error": None}}


def _patch_github(monkeypatch, fake):
    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def _fake_exec(workspace_id):
        yield fake

    monkeypatch.setattr(gh_checks, "_executor", _fake_exec)
    monkeypatch.setattr(ticket_pr_merge, "github_connected", lambda db, wid: True)


# --- US-301: Goal prerequisites & post-BYOK switch offer ---

def _edition(**overrides):
    return dataclasses.replace(editions.current(), **overrides)


def test_us301_goal_prerequisites_full_progression_and_reload_idempotency(world, monkeypatch):
    with world.sessions() as db:
        ws, owner = _make_solo_workspace(db)
        base_ed = editions.current()
        monkeypatch.setattr(editions, "current", lambda: dataclasses.replace(base_ed, calls_composio=True, independent_approval_lock="off"))

        s1 = check_goal_prerequisites(db, ws.id)
        assert s1["next_step"] == "llm_key" and s1["next_card"]["type"] == "model_key@1"
        assert s1 == check_goal_prerequisites(db, ws.id)  # reload-idempotent

        db.add(UserApiKey(workspace_id=ws.id, provider="openrouter", encrypted_key="enc", is_active=True))
        db.flush()
        s2 = check_goal_prerequisites(db, ws.id)
        assert s2["next_step"] == "github" and s2["next_card"] == {"type": "connect_app@1", "app_name": "GITHUB", "display_name": "GitHub"}

        # Enterprise edition offers github_app setup_connection@1 instead of Composio connect_app@1
        monkeypatch.setattr(editions, "current", lambda: dataclasses.replace(base_ed, calls_composio=False, independent_approval_lock="off"))
        s2_ent = check_goal_prerequisites(db, ws.id)
        assert s2_ent["next_step"] == "github" and s2_ent["next_card"]["type"] == "setup_connection@1"
        assert s2_ent["next_card"]["credential_type"] == "github_app"

        monkeypatch.setattr(editions, "current", lambda: dataclasses.replace(base_ed, calls_composio=True, independent_approval_lock="off"))
        _seed_github_composio(db, ws.id)
        s3 = check_goal_prerequisites(db, ws.id)
        assert s3["next_step"] == "deploy_target" and s3["next_card"]["credential_type"] == "google_firebase_hosting"

        cred = _seed_firebase_cred(db, ws.id)
        s4 = check_goal_prerequisites(db, ws.id)
        assert s4["next_step"] == "pdlc_app" and s4["recommended_action"] == "platform_bootstrap_site_pdlc"
        assert "enc-placeholder" not in json.dumps(s4)

        db.add(PdlcApp(
            workspace_id=ws.id, name="site", repository="daarthur/site", folder=".", default_branch="main",
            detected_config={"sandbox_mode": "none", "deploy_credential_id": cred.id}, created_by=owner.id, updated_by=owner.id,
        ))
        db.flush()
        s5 = check_goal_prerequisites(db, ws.id)
        assert s5["ready"] is True and s5["next_step"] == "workflow"


def test_us301_post_byok_auto_can_run_carries_validated_switch_offer(monkeypatch):
    from services import auto_model_move as amm

    fake_auto = SimpleNamespace(model_config={"provider": "openai", "model_id": "gpt-trial"})
    fake_target = SimpleNamespace(serving_provider="anthropic", model_id="claude-sonnet-4", workspace_id=None)
    monkeypatch.setattr(amm, "auto_row", lambda db, wid: fake_auto)
    monkeypatch.setattr(amm, "auto_route", lambda auto: ("openai", "gpt-trial"))
    monkeypatch.setattr(amm.provider_access, "workspace_provider_access", lambda db, wid: {})
    monkeypatch.setattr(amm, "call_state", lambda p, m, a: SimpleNamespace(served=True))
    monkeypatch.setattr(amm, "suggested_row", lambda db, slug, active_only=True: fake_target)
    monkeypatch.setattr(amm, "auto_move_refusal", lambda db, wid, t: None)

    res = move_auto_after_key(db=SimpleNamespace(rollback=lambda: None), workspace_id=uuid.uuid4(), provider="anthropic")
    assert res.moved is False and res.code == CODE_CAN_RUN
    assert res.suggested_provider == "anthropic" and res.suggested_model_id == "claude-sonnet-4"

    # When validation refuses the suggested model, no switch offer is attached
    monkeypatch.setattr(amm, "auto_move_refusal", lambda db, wid, t: "Model blocked by policy")
    res_refused = move_auto_after_key(db=SimpleNamespace(rollback=lambda: None), workspace_id=uuid.uuid4(), provider="anthropic")
    assert res_refused.code == CODE_CAN_RUN and res_refused.suggested_provider is None and res_refused.suggested_model_id is None


# --- US-302: app_yaml, detect, ADMIN_ONLY_FIELDS, bootstrap, workflow_sandbox ---

def test_us302_app_yaml_detect_and_sandbox_none_never_bypasses_container():
    cfg = parse_app_yaml("version: 1\nname: demo-site\nsandbox_mode: none\n")
    assert cfg.sandbox_mode == "none"
    detected = detect_app_from_files({".automatos/app.yaml": "version: 1\nsandbox_mode: none\n"}, repository="daarthur/demo")
    assert detected.sandbox_mode == "none" and detected.to_dict()["sandbox_mode"] == "none"
    with pytest.raises(AppYamlError):
        parse_app_yaml("version: 1\nsandbox_mode: host_root\n")


def test_us302_bootstrap_private_repo_no_policy_mutation_no_downgrade_and_sandbox_block(world, monkeypatch):
    fake_gh = _FakeSiteGitHub()
    _patch_github(monkeypatch, fake_gh)

    with world.sessions() as db:
        ws, owner = _make_solo_workspace(db)
        cred = _seed_firebase_cred(db, ws.id)
        db.commit()

        # Non-admin refused
        ed_sfx = uuid.uuid4().hex[:6]
        editor = User(username=f"ed-{ed_sfx}", email=f"ed-{ed_sfx}@example.com", name="Ed", is_active=True)
        db.add(editor)
        db.flush()
        db.add(WorkspaceMember(workspace_id=ws.id, user_id=editor.id, role="editor", is_active=True))
        db.commit()
        with pytest.raises(ZeroToSiteError, match="workspace:manage"):
            asyncio.run(bootstrap_zero_to_site_pdlc(
                db, ws.id, actor_id=editor.id, deploy_credential_id=cred.id, create_repo_name="my-site",
            ))

        # Cross-workspace credential refused
        ws2, _ = _make_solo_workspace(db)
        other_cred = _seed_firebase_cred(db, ws2.id, name="Other WS Firebase")
        db.commit()
        with pytest.raises(ZeroToSiteError, match="google_firebase_hosting"):
            asyncio.run(bootstrap_zero_to_site_pdlc(
                db, ws.id, actor_id=owner.id, deploy_credential_id=other_cred.id, create_repo_name="my-site",
            ))

        # Admin creates private repo & registers zero-sandbox PdlcApp
        boot = asyncio.run(bootstrap_zero_to_site_pdlc(
            db, ws.id, actor_id=owner.id, deploy_credential_id=cred.id, create_repo_name="my-draft-site",
        ))
        assert boot["repository"] == "daarthur/my-draft-site" and boot["sandbox_mode"] == "none"
        assert fake_gh.created_repos[0][1]["private"] is True
        # NEVER mutates PdlcApprovalSetting or silently creates/starts workflows
        assert db.query(PdlcApprovalSetting).filter(PdlcApprovalSetting.workspace_id == ws.id).count() == 0
        assert db.query(WorkflowDefinition).filter(WorkflowDefinition.workspace_id == ws.id).count() == 0
        assert db.query(WorkflowRun).filter(WorkflowRun.workspace_id == ws.id).count() == 0

        # workflow_sandbox refuses sandbox_mode="none" apps (never bypasses container sandbox!)
        monkeypatch.setattr(workflow_sandbox, "SessionLocal", world.sessions)
        with pytest.raises(SandboxPolicyError, match="sandbox_mode='none'"):
            workflow_sandbox._load_app_config(ws.id, boot["app_id"])

        # Case-insensitive & monorepo-safe: refuses to overwrite/downgrade an existing container PdlcApp
        db.add(PdlcApp(
            workspace_id=ws.id, name="prod-api", repository="DaArthur/Prod-API", folder="api", default_branch="main",
            check_command="pytest", detected_config={"sandbox_mode": "container"}, created_by=owner.id, updated_by=owner.id,
        ))
        db.commit()
        with pytest.raises(ZeroToSiteError, match="refusing to overwrite or downgrade"):
            asyncio.run(bootstrap_zero_to_site_pdlc(
                db, ws.id, actor_id=owner.id, deploy_credential_id=cred.id, repository="daarthur/prod-api",
            ))

        # Verify a reviewable WorkflowDraft was created (never silently saved/confirmed/started!)
        assert db.query(WorkflowDraft).filter(WorkflowDraft.workspace_id == ws.id).count() == 1
        assert db.query(WorkflowDefinition).filter(WorkflowDefinition.workspace_id == ws.id).count() == 0
        assert db.query(WorkflowRun).filter(WorkflowRun.workspace_id == ws.id).count() == 0


# --- US-303: site checks & full end-to-end draft-site-to-deploy workflow run ---

def test_us303_commit_site_draft_and_merge_site_pr_security_guards(world, monkeypatch):
    fake_gh = _FakeSiteGitHub(has_base_app_yaml=True)
    _patch_github(monkeypatch, fake_gh)
    monkeypatch.setattr(site_checks, "SessionLocal", world.sessions)
    monkeypatch.setattr(deploy_checks, "SessionLocal", world.sessions)

    # Rejects non-site branch prefix & secret token in draft
    with pytest.raises(CheckFailed, match="automatos/task-draft-site-"):
        asyncio.run(site_checks.do_commit_site_draft(Call(
            world.id, uuid.uuid4(), "commit",
            {"repo": "daarthur/site", "branch": "automatos/task-other", "base": "main", "site_title": "Hi", "site_summary": "Ok", "files_json": ""},
            None,
        )))
    with pytest.raises(CheckFailed, match="secret"):
        asyncio.run(site_checks.do_commit_site_draft(Call(
            world.id, uuid.uuid4(), "commit",
            {"repo": "daarthur/site", "branch": "automatos/task-draft-site-s1", "base": "main", "site_title": "ghp_1234567890abcdefghij123456", "site_summary": "Ok", "files_json": ""},
            None,
        )))

    # Unregistered repo rejected BEFORE any outbound GitHub commit or Firebase preview deploy
    with pytest.raises(CheckFailed, match="not registered"):
        asyncio.run(site_checks.do_commit_site_draft(Call(
            world.id, uuid.uuid4(), "commit",
            {"repo": "daarthur/site", "branch": "automatos/task-draft-site-s1", "base": "main", "site_title": "Hello", "site_summary": "World", "files_json": ""},
            None,
        )))
    with pytest.raises(CheckFailed, match="not registered"):
        asyncio.run(deploy_checks.do_deploy_preview(Call(
            world.id, uuid.uuid4(), "preview",
            {"repo": "daarthur/site", "commit": DRAFT_SHA, "credential_id": 999, "channel_id": "pr-1", "public_dir": "", "expire_ttl": "7d"},
            None,
        )))

    # Register site app pinned to cred_a, verify mismatched credential_id fails closed
    with world.sessions() as db:
        cred_a = _seed_firebase_cred(db, world.id, name="Staging FB")
        cred_b = _seed_firebase_cred(db, world.id, name="Prod FB")
        db.add(PdlcApp(
            workspace_id=world.id, name="site", repository="daarthur/site", folder=".", default_branch="main",
            detected_config={"sandbox_mode": "none", "deploy_credential_id": cred_a.id},
            created_by=world.people["owner"], updated_by=world.people["owner"],
        ))
        db.commit()
        cred_b_id = cred_b.id

    with pytest.raises(CheckFailed, match="pinned deploy credential"):
        asyncio.run(deploy_checks.do_deploy_preview(Call(
            world.id, uuid.uuid4(), "preview",
            {"repo": "daarthur/site", "commit": DRAFT_SHA, "credential_id": cred_b_id, "channel_id": "pr-1", "public_dir": "", "expire_ttl": "7d"},
            None,
        )))

    # When base already has .automatos/app.yaml, commit-site-draft does NOT overwrite it
    ans = asyncio.run(site_checks.do_commit_site_draft(Call(
        world.id, uuid.uuid4(), "commit",
        {"repo": "daarthur/site", "branch": "automatos/task-draft-site-s1", "base": "main", "site_title": "Hello", "site_summary": "World", "files_json": ""},
        None,
    )))
    assert ans["commit_sha"] == DRAFT_SHA
    assert ".automatos/app.yaml" not in ans["files_committed"]

    # already_commit_site_draft returns None on partial commit (missing styles.css)
    partial_ans = asyncio.run(site_checks.already_commit_site_draft(Call(
        world.id, uuid.uuid4(), "commit",
        {"repo": "daarthur/site", "branch": "automatos/task-draft-site-s1", "base": "main", "site_title": "Hello", "site_summary": "World", "files_json": ""},
        None,
    )))
    assert partial_ans is None

    # merge-site-pr refuses unregistered repo & refuses when core_pr_merge=False
    with pytest.raises(CheckFailed, match="not registered"):
        asyncio.run(site_checks.do_merge_site_pr(Call(
            world.id, uuid.uuid4(), "merge", {"repo": "daarthur/unregistered", "number": 1, "commit": DRAFT_SHA, "into": "main"}, None,
        )))
    base_ed = editions.current()
    monkeypatch.setattr(editions, "current", lambda: dataclasses.replace(base_ed, core_pr_merge=False, independent_approval_lock="off"))
    with pytest.raises(CheckFailed, match="disabled in enterprise edition"):
        asyncio.run(site_checks.do_merge_site_pr(Call(
            world.id, uuid.uuid4(), "merge", {"repo": "daarthur/site", "number": 1, "commit": DRAFT_SHA, "into": "main"}, None,
        )))


def test_us303_runtime_approval_mode_solo_vs_team_vs_enterprise_lock(world, monkeypatch):
    monkeypatch.setattr(site_checks, "SessionLocal", world.sessions)
    base_ed = editions.current()
    with world.sessions() as db:
        ws, owner = _make_solo_workspace(db)
        monkeypatch.setattr(editions, "current", lambda: dataclasses.replace(
            base_ed, pdlc_default_approval_policy="flexible", independent_approval_lock="off",
        ))
        solo = site_checks._evaluate_site_approval_mode_sync(ws.id, uuid.uuid4())
        assert solo["mode"] == "solo" and solo["approval_step_id"] == "approve-live-solo"

        # Enterprise Layer 1 lock forces independent even for 1-member workspace
        monkeypatch.setattr(editions, "current", lambda: dataclasses.replace(
            base_ed, pdlc_default_approval_policy="flexible", independent_approval_lock="production_and_sensitive",
        ))
        locked = site_checks._evaluate_site_approval_mode_sync(ws.id, uuid.uuid4())
        assert locked["mode"] == "independent" and locked["approval_step_id"] == "approve-live-independent"

        # Adding a 2nd workspace member switches immediately to independent without re-bootstrapping
        monkeypatch.setattr(editions, "current", lambda: dataclasses.replace(
            base_ed, pdlc_default_approval_policy="flexible", independent_approval_lock="off",
        ))
        tm_sfx = uuid.uuid4().hex[:6]
        teammate = User(username=f"tm-{tm_sfx}", email=f"tm-{tm_sfx}@example.com", name="Teammate", is_active=True)
        db.add(teammate)
        db.flush()
        db.add(WorkspaceMember(workspace_id=ws.id, user_id=teammate.id, role="admin", is_active=True))
        db.commit()
        team = site_checks._evaluate_site_approval_mode_sync(ws.id, uuid.uuid4())
        assert team["mode"] == "independent" and team["active_members"] == 2 and team["approval_step_id"] == "approve-live-independent"


def test_us303_end_to_end_draft_site_to_deploy_workflow_run(world, monkeypatch):
    fake_gh = _FakeSiteGitHub(has_base_app_yaml=False)
    _patch_github(monkeypatch, fake_gh)
    monkeypatch.setattr(site_checks, "SessionLocal", world.sessions)
    monkeypatch.setattr(deploy_checks, "SessionLocal", world.sessions)
    monkeypatch.setattr(deploy_checks, "_fetch_commit_files", AsyncMock(return_value={"index.html": b"<h1>Hi</h1>"}))

    fake_fb = SimpleNamespace(
        get_channel_release_info=AsyncMock(return_value=None),
        get_live_release_info=AsyncMock(return_value=None),
        deploy_preview=AsyncMock(return_value=PreviewDeployResult(
            project_id="ddef-demo", site_id="ddef-demo", channel_id="preview-e2e",
            version_name=VERSION_NAME, preview_url=PREVIEW_URL, release_name="rel-1",
            file_count=1, uploaded_count=1, content_manifest_sha256="a" * 64,
        )),
        promote_live=AsyncMock(return_value=LivePromoteResult(
            project_id="ddef-demo", site_id="ddef-demo", version_name=VERSION_NAME,
            live_url=LIVE_URL, release_name="rel-live",
        )),
    )
    base_ed = editions.current()
    monkeypatch.setattr(deploy_checks, "_resolve_executor", AsyncMock(return_value=(fake_fb, "ddef-demo", "ddef-demo")))
    monkeypatch.setattr(editions, "current", lambda: dataclasses.replace(
        base_ed, core_pr_merge=True, pdlc_default_approval_policy="flexible", independent_approval_lock="off",
    ))

    with world.sessions() as db:
        cred = _seed_firebase_cred(db, world.id)
        db.add(PdlcApp(
            workspace_id=world.id, name="demo-site", repository="daarthur/demo-site", folder=".", default_branch="main",
            detected_config={"sandbox_mode": "none", "deploy_credential_id": cred.id},
            created_by=world.people["owner"], updated_by=world.people["owner"],
        ))
        db.commit()
        cred_id = cred.id

    # world has multiple members -> runtime check picks approve-live-independent!
    from services.workflow_engine import start, store
    with world.sessions() as db:
        saved = store.create(db, world.id, draft_site_workflow_yaml(), saved_by=world.people["owner"])
        store.let_run(db, world.id, saved.definition_id, saved.version, world.people["admin"])
        run = start.start(
            db, world.id, saved.definition_id,
            {
                "repo": "daarthur/demo-site",
                "branch": "automatos/task-draft-site-e2e",
                "base": "main",
                "credential-id": cred_id,
                "channel-id": "preview-e2e",
                "site-title": "Demo Site",
                "site-summary": "Built from chat",
                "public-dir": ".",
            },
            start.Starter(person=world.people["owner"], created_by="user:owner"),
        )
        run_id = run.id
        db.commit()

    world.go(run_id)
    assert world.step(run_id, "commit-site-draft")["state"] == "done"
    assert ".automatos/app.yaml" in world.step(run_id, "commit-site-draft")["answer"]["files_committed"]
    assert world.step(run_id, "deploy-preview")["answer"]["preview_url"] == PREVIEW_URL
    assert world.step(run_id, "site-approval-mode")["answer"]["mode"] == "independent"

    # Independent admin approves -> mark-pr-ready -> merge-site-pr -> promote-preview finishes!
    world.answer(run_id, "approve-live-independent", "admin")
    final = world.go(run_id)
    assert final.state == "finished"
    assert world.step(run_id, "merge-site-pr")["answer"]["merged_as"] == MERGE_SHA
    assert world.step(run_id, "promote-preview")["answer"]["live_url"] == LIVE_URL
    assert fake_fb.promote_live.await_count == 1


# --- US-304: Auto tools, OWNER_ONLY_ACTIONS, turn_parts & secret refusal ---

def test_us304_auto_tools_owner_only_secret_guards_and_turn_parts(world, monkeypatch):
    assert "platform_bootstrap_site_pdlc" in OWNER_ONLY_ACTIONS
    assert is_owner_only("platform_bootstrap_site_pdlc", {"deploy_credential_id": 1}) is True

    with world.sessions() as db:
        ws, owner = _make_solo_workspace(db)
        ed2_sfx = uuid.uuid4().hex[:6]
        editor = User(username=f"ed2-{ed2_sfx}", email=f"ed2-{ed2_sfx}@example.com", name="Ed2", is_active=True)
        db.add(editor)
        db.flush()
        db.add(WorkspaceMember(workspace_id=ws.id, user_id=editor.id, role="editor", is_active=True))
        db.commit()

        # Secret-shaped parameters refused immediately
        sec_res = asyncio.run(check_site_setup(db, ws.id, {"goal": "sk-proj-1234567890abcdefghijklmnop"}))
        assert sec_res["success"] is False and sec_res["error_code"] == "secret_in_chat"

        # Non-admin gets progress checklist with next_card stripped
        ed_res = asyncio.run(check_site_setup(db, ws.id, {"_driving_user_id": editor.id}))
        assert ed_res["success"] is True and ed_res["next_card"] is None and ed_res["admin_required_for_setup"] is True

        # Admin gets verified model_key@1 card surfaced cleanly by turn_parts
        own_res = asyncio.run(check_site_setup(db, ws.id, {"_driving_user_id": owner.id}))
        assert own_res["success"] is True and own_res["next_card"]["type"] == "model_key@1"
        tracker = SimpleNamespace(outcomes=[("platform_check_site_setup", {}, own_res)])
        parts = turn_parts(SimpleNamespace(), tracker)
        assert any(p["type"] == "model_key@1" and p["provider"] == "openrouter" for p in parts)

        # Confirmation card shows target repo, Firebase credential name, and approval posture
        cred = _seed_firebase_cred(db, ws.id, name="DDEF Spark Free")
        db.commit()
        q = platform_question(
            db, ws.id, "platform_bootstrap_site_pdlc",
            {"create_repo_name": "chat-site", "deploy_credential_id": cred.id},
            "set up a GitHub site repository",
        )
        assert "chat-site" in q and "DDEF Spark Free" in q and "live approval posture" in q

        # bootstrap_site_pdlc creates a reviewable workflow draft (workflow_card@1) without silently saving/starting
        fake_gh = _FakeSiteGitHub()
        _patch_github(monkeypatch, fake_gh)
        boot_res = asyncio.run(bootstrap_site_pdlc(db, ws.id, {
            "_driving_user_id": owner.id,
            "deploy_credential_id": cred.id,
            "create_repo_name": "chat-site",
        }))
        assert boot_res["success"] is True
        assert boot_res["workflow_installed"] is False and boot_res["workflow_draft_id"]
        assert boot_res["workflow_start_offer"]["workflow_name"] == "draft-site-to-deploy"
        wf_parts = turn_parts(SimpleNamespace(), SimpleNamespace(outcomes=[("platform_bootstrap_site_pdlc", {}, boot_res)]))
        assert any(p["type"] == "workflow_card@1" and p["kind"] == "draft" for p in wf_parts)
        assert db.query(WorkflowDefinition).filter(WorkflowDefinition.workspace_id == ws.id).count() == 0
        assert db.query(WorkflowRun).filter(WorkflowRun.workspace_id == ws.id).count() == 0


def test_us301_install_managed_env_key_and_natural_language_goal_normalization(world, monkeypatch):
    from services import provider_access
    from services.onboarding import goal_prerequisites as gp

    # Natural-language site publishing goal and whitespace-only default normalize cleanly; unrelated goals still fail
    assert gp.normalize_goal("   ") == "publish_site"
    assert gp.normalize_goal("Publish a website for DDEF Studios to Firebase Hosting") == "publish_site"
    assert gp.normalize_goal("deploy my draft site") == "publish_site"
    with pytest.raises(ValueError, match="Unsupported onboarding goal"):
        gp.normalize_goal("provision_kubernetes_cluster")
    with pytest.raises(ValueError, match="Unsupported onboarding goal"):
        gp.normalize_goal("audit_website_security")
    with pytest.raises(ValueError, match="Unsupported onboarding goal"):
        gp.normalize_goal("publish composite package")
    with pytest.raises(ValueError, match="Unsupported onboarding goal"):
        gp.normalize_goal("audit website hosting security")

    with world.sessions() as db:
        ws, _ = _make_solo_workspace(db)
        # Local install env key (pays='install_key') satisfies llm_key even when workspace_keys_allowed() is True
        monkeypatch.setattr(gp.llm_registry, "workspace_keys_allowed", lambda: True)
        monkeypatch.setattr(
            provider_access,
            "workspace_provider_access",
            lambda _db, _ws: {
                "openrouter": provider_access.ProviderAccess(
                    provider="openrouter", is_callable=True, lane="env", pays=provider_access.PAYS_INSTALL_KEY,
                )
            },
        )
        res_local = check_goal_prerequisites(db, ws.id)
        llm_step = next(s for s in res_local["steps"] if s["id"] == "llm_key")
        assert llm_step["status"] == "done" and llm_step["details"]["install_managed"] is True

        # Hosted SaaS bundled credits (pays='credits') still prompts for BYOK key
        monkeypatch.setattr(
            provider_access,
            "workspace_provider_access",
            lambda _db, _ws: {
                "openrouter": provider_access.ProviderAccess(
                    provider="openrouter", is_callable=True, lane="operator_workspace", pays=provider_access.PAYS_CREDITS,
                )
            },
        )
        res_saas = check_goal_prerequisites(db, ws.id)
        assert res_saas["next_step"] == "llm_key" and res_saas["next_card"]["type"] == "model_key@1"
