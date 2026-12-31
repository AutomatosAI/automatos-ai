"""A workspace with an app and runs of the built-in checks, for the tests of PDLC in words.

``Place.check`` writes a run in the shape that the engine leaves (``test_the_shape_is_the_engines_own`` holds it to that), so a
test can say in one line how a check ended. ``GitHub`` stands in for the workspace's connection and keeps what it was asked."""
from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional

from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import event

from api import pdlc_changes, pdlc_home
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from core.models.approval_grants import SUBJECT_WORKFLOW_STEP, ApprovalGrant
from core.models.core import User
from core.models.pdlc_apps import PdlcApp
from core.models.workflow_definitions import WorkflowRun
from core.models.workspaces import Workspace
from core.workspaces.models import WorkspaceMember
from services.pdlc.approvals import upsert_user_github_link
from services.pdlc.prove_pr import PROVE_PR_WORKFLOW_YAML
from services.pdlc.release_build import RELEASE_BUILD_WORKFLOW_YAML
from services.pdlc.ticket_to_merge import TICKET_TO_MERGE_WORKFLOW_YAML
from services.workflow_engine import store
from services.workflow_engine.checks import github as github_checks
from tests.helpers_prd294_prompts import db_session
from tests.helpers_prd320 import bell

# The session is joined by SAVEPOINT, because a route may roll back. ``bell``: a workflow is saved, which leaves a notice.
FIXTURES = (bell, db_session)
COMMIT, NEWER = "1" * 40, "2" * 40
ROLES = {"owner": "owner", "admin": "admin", "alice": "editor", "bob": "editor", "viewer": "viewer"}
ALLOWED = {"verdict": "ALLOW", "passed": True, "escalates_to_sensitive": False}
_FILES = {"prove": PROVE_PR_WORKFLOW_YAML, "ticket": TICKET_TO_MERGE_WORKFLOW_YAML, "release": RELEASE_BUILD_WORKFLOW_YAML}


def tests_said(outcome: str = "passed", *, ran: int = 48, failed: tuple = (), on_main: tuple = (), commit: str = COMMIT, log: str = "") -> Dict[str, Any]:
    return {"outcome": outcome, "passed": outcome == "passed", "counted": outcome in ("passed", "failed"), "commit": commit,
            "tests_run": ran if outcome in ("passed", "failed") else 0, "failed_count": len(failed), "failed_tests": "\n".join(failed),
            "main_failed_tests": "\n".join(on_main), "new_failed_tests": "\n".join(one for one in failed if one not in on_main), "log": log}


def done(answer: Mapping[str, Any]) -> Dict[str, Any]:
    return {"state": "done", "answer": dict(answer), "gave": dict(answer), "ended": datetime.now(timezone.utc).isoformat()}


class Place:
    def __init__(self, db: Any, name: str = "Acme") -> None:
        self.db, base = db, int(uuid.uuid4().int % 700_000_000) + 1_000_000
        self.people = {who: User(id=base + at, clerk_user_id=f"u_{base + at}", email=f"{who}.{base}@example.com", username=f"{who}_{base}",
                                 name=who.capitalize(), is_active=True) for at, who in enumerate(ROLES)}
        db.add_all(self.people.values())
        db.flush()
        self.workspace = Workspace(id=uuid.uuid4(), name=name, slug=f"words-{uuid.uuid4().hex[:10]}", owner_id=self.people["owner"].id)
        db.add(self.workspace)
        db.flush()
        for who, role in ROLES.items():
            db.add(WorkspaceMember(workspace_id=self.workspace.id, user_id=self.people[who].id, role=role, is_active=True))
        self.app = self.add_app("Customer Portal", "acme/portal")
        self.definitions: Dict[str, Any] = {}
        upsert_user_github_link(db, self.workspace.id, self.people["alice"].id, "alice-gh")
        db.commit()

    def add_app(self, name: str, repository: str, *, folder: str = ".", **fields: Any) -> PdlcApp:
        app = PdlcApp(workspace_id=self.workspace.id, name=name, repository=repository, folder=folder, default_branch="main", check_command="pytest -q", **fields)
        self.db.add(app)
        self.db.flush()
        return app

    def _definition(self, kind: str) -> Any:
        if kind not in self.definitions:
            self.definitions[kind] = store.create(self.db, self.workspace.id, _FILES[kind], saved_by=self.people["admin"].id)
        return self.definitions[kind]

    def run(self, kind: str, facts: Mapping[str, Any], because: Mapping[str, Any], steps: Mapping[str, Any], *, state: str = "finished",
            by: str = "admin", ago: timedelta = timedelta(hours=1), **fields: Any) -> WorkflowRun:
        version, started = self._definition(kind), datetime.now(timezone.utc) - ago
        record = {"steps": dict(steps), **fields.pop("record", {})}
        run = WorkflowRun(
            workspace_id=self.workspace.id, definition_id=version.definition_id, version=version.version, title="A run", about="about it",
            facts=dict(facts), because=dict(because), record=record, state=state, started_by=self.people[by].id if by else None, started_at=started,
            ended_at=None if state in ("running", "paused") else started + timedelta(minutes=5), **fields)
        self.db.add(run)
        self.db.flush()
        return run

    def check(self, tests: Optional[Mapping[str, Any]] = None, *, pull: int = 42, title: Any = "Add card payments", sensitive: bool = False,
              integrity: Optional[Mapping[str, Any]] = ALLOWED, authors: tuple = ("alice-gh",), app: Optional[PdlcApp] = None, waits: bool = False,
              commit: str = COMMIT, **fields: Any) -> WorkflowRun:
        """A check of a pull request that looked at the tests and at the risk. ``waits``: it asks for an approval now."""
        app = app or self.app
        tests = tests if tests is not None else tests_said(commit=commit)
        steps = {"policy": done({"policy": "separate"}), "check": done(tests), "risk": done({
            "tier": "sensitive" if sensitive else "standard", "is_sensitive": sensitive, "reasons": "Standard code change.", "changed_tests": ""})}
        steps["approve-standard-separate"] = {"state": "waiting", "why": "Waiting for a yes"} if waits else {"state": "off"}
        record = {"base_sha": "0" * 40, **({"test_integrity": dict(integrity)} if integrity else {})}
        run = self.run("prove", {"app": str(app.id), "repo": app.repository, "pull": pull, "commit": commit, "branch": "main", "is-fork": False}, {
            "source": "pdlc_prove_pr", "authors": list(authors), "pr_url": f"https://github.com/{app.repository}/pull/{pull}", "title": title},
            steps, state=fields.pop("state", "running" if waits else "finished"), record={**record, **fields.pop("record", {})}, **fields)
        if waits:
            self.card(run, "approve-standard-separate")
        return run

    def card(self, run: WorkflowRun, step: str, *, sort: str = "approval", sources: tuple = ("role:editor",), askers: tuple = ("alice",), **details: Any) -> ApprovalGrant:
        card = ApprovalGrant(
            workspace_id=self.workspace.id, subject_type=SUBJECT_WORKFLOW_STEP, subject_id=f"{run.id}:{step}", status="pending", reason="waits", details={
                "run": str(run.id), "step": step, "sort": sort, "from": list(sources), "askers": [self.people[one].id for one in askers], "people": {},
                "opened": "2026-01-01T00:00:00+00:00", "asker_may": False, "step_sensitivity": "standard", "policy_at_time": "separate", "covers": [], **details})
        self.db.add(card)
        self.db.flush()
        return card

    def client(self, who: Optional[str], other: Optional["Place"] = None) -> TestClient:
        """What ``who`` of this workspace sees, or of ``other`` when they look at that one."""
        web = FastAPI()
        web.include_router(pdlc_changes.router)
        web.include_router(pdlc_home.router)
        person = self.people[who] if who else None
        web.dependency_overrides[get_db] = lambda: self.db
        web.dependency_overrides[get_request_context_hybrid] = lambda: RequestContext(
            user=SimpleNamespace(id=person.id, clerk_user_id=person.clerk_user_id, email=person.email, system_role="user") if person else None,
            workspace_id=(other or self).workspace.id, auth_type="clerk")
        return TestClient(web)


class GitHub:
    """The workspace's GitHub connection. ``says``: an answer for each action, or an error's text. ``meanwhile``: what happens, once,
    while GitHub is asked for an action."""

    def __init__(self, monkeypatch: Any, **says: Any) -> None:
        self.asked: List[tuple] = []
        self.says: Dict[str, Any] = {
            "GITHUB_GET_A_PULL_REQUEST": {"state": "open", "merged": False, "head": {"sha": COMMIT}, "base": {"ref": "main"}},
            "GITHUB_LIST_COMMITS_ON_A_PULL_REQUEST": {"commits": []},
            "GITHUB_CREATE_AN_ISSUE_COMMENT": {"id": 9, "html_url": "https://github.com/acme/portal/pull/42#issuecomment-9"}, **says}
        self.meanwhile: Dict[str, Any] = {}

        @asynccontextmanager
        async def connection(_workspace_id):
            yield self

        monkeypatch.setattr(github_checks, "_executor", connection)

    async def execute(self, *, action: str, params: Mapping[str, Any], **_rest: Any) -> Dict[str, Any]:
        self.asked.append((action, dict(params)))
        self.meanwhile.pop(action, lambda: None)()
        said = self.says.get(action, "not wired")
        return {"success": False, "error": said} if isinstance(said, str) else {"success": True, "data": said}

    @property
    def comments(self) -> List[str]:
        return [params["body"] for action, params in self.asked if "COMMENT" in action]


class Queries:
    """Counts what is sent to the database, and keeps every statement that writes."""

    def __init__(self, db: Any) -> None:
        self.engine, self.count, self.writes = db.get_bind(), 0, []

    def _see(self, _conn, _cursor, statement, *_rest) -> None:
        self.count += 1
        if statement.lstrip().split(" ", 1)[0].upper() in ("INSERT", "UPDATE", "DELETE") or "FOR UPDATE" in statement:
            self.writes.append(statement)

    def __enter__(self) -> "Queries":
        event.listen(self.engine, "before_cursor_execute", self._see)
        return self

    def __exit__(self, *_problem: Any) -> None:
        event.remove(self.engine, "before_cursor_execute", self._see)
