"""PRD-316: what the tests of signed changes share: a passkey made of software, the Executor's messages, and a board.

- ``Passkey``: signs as a browser and an authenticator do together, and can be told to get any part wrong;
- ``hello_of``: the Executor's introduction, listing the keys it knows;
- ``draft_of``: the exact change an Executor writes for what was asked;
- ``approval_text``: the approval as the browser builds it from the document it was shown;
- ``Board``: a workspace with a ticket, people of each role and an Executor, on the real routes and services.

``Board`` runs on the suite's transactional session, joined by SAVEPOINT, so a route's commit stays inside the test: a
test file imports the ``board`` and ``db_session`` fixtures from here.
"""
from __future__ import annotations

import base64
import hashlib
import json
import time
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

from services.changes.approvals import SCHEMA as GRANT_SCHEMA, approval_id, challenge_of
from services.changes.canonical import canonical_text, domain_hash
from services.changes.documents import SCHEMA as DOCUMENT_SCHEMA
from services.changes.hello import digest_of
from services.changes.passkeys import key_id

EXAMPLES = json.loads((Path(__file__).parent / "fixtures" / "signed_approvals" / "examples.json").read_text("utf-8"))
SITE = "https://app.example.com"
EXECUTOR = "prod-eu-1"
PRESENT_AND_VERIFIED, PRESENT_ONLY, SYNCED = 0x05, 0x01, 0x0D
CHANGES, KEYS, GRANTS = "/api/v1/changes", "/api/v1/approver-keys", "/api/v1/approval-grants"


def b64(raw: bytes) -> str:
    """Standard base64, as the contract writes bytes."""
    return base64.b64encode(raw).decode("ascii")


class Passkey:
    """A P-256 key that signs what a browser and an authenticator would."""

    def __init__(self) -> None:
        self._private = ec.generate_private_key(ec.SECP256R1())
        self.public_key = b64(self._private.public_key().public_bytes(
            serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo))
        self.keyid = key_id(self.public_key)
        self.credential_id = base64.urlsafe_b64encode(uuid.uuid4().bytes).rstrip(b"=").decode("ascii")

    def sign(self, challenge: bytes, *, site: str = SITE, host: Optional[str] = None, flags: int = PRESENT_AND_VERIFIED,
             kind: str = "webauthn.get", cross_origin: Any = False) -> Dict[str, str]:
        """The three parts of a signature over ``challenge``. Each argument is one thing to get wrong."""
        client = json.dumps({"type": kind, "origin": site, "crossOrigin": cross_origin,
                             "challenge": base64.urlsafe_b64encode(challenge).rstrip(b"=").decode("ascii")}).encode()
        home = host or site.split("://", 1)[1].split(":", 1)[0]
        authenticator = hashlib.sha256(home.encode()).digest() + bytes([flags]) + (7).to_bytes(4, "big")
        signature = self._private.sign(authenticator + hashlib.sha256(client).digest(), ec.ECDSA(hashes.SHA256()))
        return {"sig": b64(signature), "authenticator_data": b64(authenticator), "client_data_json": b64(client)}


def template(name: str = "scale-service", risk: str = "low") -> Dict[str, Any]:
    """One template of the Executor's, as its introduction lists it."""
    return {**EXAMPLES["hello"]["body"]["templates"][0], "name": name, "risk": risk}


def hello_of(*keys: Any, max_risk: str = "high", templates: Optional[List[Dict[str, Any]]] = None,
             **changed: Any) -> Dict[str, Any]:
    """The Executor's introduction; each of ``keys`` is ``(Passkey, users.id)``."""
    known = [{"keyid": key.keyid, "subject": f"user:{person}", "max_risk": max_risk, "templates": ["*"]}
             for key, person in keys]
    return {**EXAMPLES["hello"]["body"], "executor_id": EXECUTOR, "approver_keys": known,
            "templates": templates or [template()], **changed}


def draft_of(asked: Dict[str, Any], risk: str = "low", **changed: Any) -> str:
    """The exact change an Executor writes for ``asked``, as it would send it."""
    patch = "--- a/deploy/api.yaml\n+++ b/deploy/api.yaml\n@@ -1 +1 @@\n-replicas: 2\n+replicas: 6\n"
    document = {
        "schema": DOCUMENT_SCHEMA, "risk": risk,
        **{name: asked[name] for name in ("ticket", "option", "proposed_by", "template", "params", "blast_radius")},
        "target": {"adapter": "gitops", "resource": asked["resource"], "paths": asked["paths"], "expects": "abc123"},
        "change": {"patch": patch, "rendered": "replicas: 6\n"},
        "rollback": {"patch": patch[::-1], "rendered": "replicas: 2\n"},
        "verify": {"query": "sum(rate(http_errors_total[5m]))", "pass_if": asked["pass_if"],
                   "window_seconds": asked["window_seconds"]},
        **changed,
    }
    return json.dumps(document)


def approval_text(change: Dict[str, Any], person: int, **changed: Any) -> str:
    """The approval the browser builds, from the hash of the document it was given and not from the server's."""
    now = int(time.time())
    return canonical_text({
        "schema": GRANT_SCHEMA, "kind": "standard", "grant_id": approval_id(change["id"]), "audience": EXECUTOR,
        "proposal_hash": domain_hash(DOCUMENT_SCHEMA, json.loads(change["document"])), "approver": f"user:{person}",
        "issued_at": now, "expires_at": now + 3_600, **changed,
    })


class Board:
    """A workspace on the real routes: a ticket, people, their keys, and the Executor's side played by hand."""

    def __init__(self, db: Any, monkeypatch: Any) -> None:
        self.db, self._patch, self.told, self._rows_of_its_own = db, monkeypatch, [], 0
        self._stand_in_for_the_notice()
        self.ws = self._workspace()
        self.ticket = self._ticket(self.ws)
        self.api_key = self._server_key(self.ws)
        self.owner, self.editor = self.person("owner"), self.person("editor")
        self._rows_of_its_own = len(self.audited())

    # ── what is there ─────────────────────────────────────────────────────────

    def _stand_in_for_the_notice(self) -> None:
        """Keep each notice instead of sending it, and give the web app an address."""
        from config import config
        from services.notification_events import change_waiting

        self._patch.setattr(config, "FRONTEND_URL", f"{SITE}/")
        self._patch.setattr(change_waiting, "_dispatch", lambda workspace_id, notice: notice)
        self._patch.setattr(change_waiting, "send_soon", lambda notice, what: self.told.append(notice))

    def _add(self, row: Any) -> Any:
        self.db.add(row)
        self.db.commit()
        return row

    def _workspace(self) -> uuid.UUID:
        from core.models.workspaces import Workspace

        return self._add(Workspace(id=uuid.uuid4(), name="prd316")).id

    def _ticket(self, workspace_id: uuid.UUID) -> Any:
        from core.models.core import BoardTask

        return self._add(BoardTask(workspace_id=workspace_id, title="Errors since the release", status="inbox"))

    def _server_key(self, workspace_id: uuid.UUID) -> uuid.UUID:
        from core.models.sdk_api_keys import SdkApiKey

        return self._add(SdkApiKey(id=uuid.uuid4(), workspace_id=workspace_id, name="Executor", key_prefix="ak_srv_",
                                   key_hash=uuid.uuid4().hex * 2, key_type="server", is_active=True)).id

    def person(self, role: Optional[str], workspace_id: Optional[uuid.UUID] = None) -> SimpleNamespace:
        """A person with ``role`` in the workspace, and a passkey of their own that nobody knows yet."""
        from core.models.core import User
        from core.workspaces.models import WorkspaceMember

        tag = uuid.uuid4().hex[:12]
        user = self._add(User(username=f"prd316-{tag}", email=f"prd316-{tag}@t.test", name=f"Person {tag[:4]}",
                              is_active=True, clerk_user_id=f"user_prd316_{tag}"))
        if role:
            self._add(WorkspaceMember(workspace_id=workspace_id or self.ws, user_id=user.id, role=role, is_active=True))
        return SimpleNamespace(pk=user.id, email=user.email, clerk_id=user.clerk_user_id, name=user.name, key=Passkey())

    # ── who is calling ────────────────────────────────────────────────────────

    def client(self, person: Any = None, *, workspace_id: Optional[uuid.UUID] = None) -> Any:
        """The routes as ``person``, or as the Executor's key when nobody is named."""
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from api import approval_grants, approver_keys, changes, changes_executor
        from core.auth.hybrid import get_request_context_hybrid
        from core.database.database import get_db

        app = FastAPI()
        for module in (changes_executor, changes, approver_keys, approval_grants):
            app.include_router(module.router)
        app.dependency_overrides[get_db] = lambda: self.db
        ctx = self._context(person, workspace_id or self.ws)
        app.dependency_overrides[get_request_context_hybrid if person else changes_executor.EXECUTOR] = lambda: ctx
        return TestClient(app)

    def _context(self, person: Any, workspace_id: uuid.UUID) -> Any:
        from core.auth.dependencies import RequestContext, UserContext

        if person is None:
            return RequestContext(workspace_id=workspace_id, user=UserContext(id="sdk:7", system_role="service"),
                                  auth_type="sdk_key", api_key_id=str(self.api_key))
        user = UserContext(id=person.clerk_id, email=person.email, system_role="user", clerk_user_id=person.clerk_id)
        return RequestContext(workspace_id=workspace_id, user=user, auth_type="clerk")

    # ── the Executor ──────────────────────────────────────────────────────────

    def introduce(self, *people: Any, **changed: Any) -> str:
        """The Executor says what it allows, knowing the keys of ``people``; its digest."""
        body = hello_of(*[(p.key, p.pk) for p in people], **changed)
        answer = self.client().post(f"{CHANGES}/hello", json=body)
        assert answer.status_code == 200, answer.text
        assert answer.json()["hello"] == digest_of(body)
        self.hello = answer.json()["hello"]
        return self.hello

    def work(self) -> Dict[str, Any]:
        """What the Executor is told to do now."""
        answer = self.client().get(f"{CHANGES}/work", params={"executor_id": EXECUTOR, "hello": self.hello})
        assert answer.status_code == 200, answer.text
        return answer.json()

    def draft(self, change_id: str, risk: str = "low", **changed: Any) -> Any:
        """The Executor sends back the exact change it was asked for."""
        asked = next(item for item in self.work()["requests"] if item["change_id"] == change_id)
        return self.client().post(f"{CHANGES}/{change_id}/draft",
                                  json={"executor_id": EXECUTOR, "document": draft_of(asked, risk, **changed)})

    def report(self, change_id: str, status: str, **changed: Any) -> Any:
        """The Executor says what it did."""
        body = {"executor_id": EXECUTOR, "grant_id": approval_id(change_id), "status": status, "at": int(time.time()),
                "code": None, "detail": None, **changed}
        return self.client().post(f"{CHANGES}/{change_id}/report", json=body)

    # ── people ────────────────────────────────────────────────────────────────

    def register(self, *people: Any) -> None:
        """Each person's passkey becomes an approval key of theirs in this workspace."""
        from core.models.change_proposals import ApproverKey

        for person in people:
            self._add(ApproverKey(workspace_id=self.ws, user_id=person.pk, keyid=person.key.keyid, name="Work laptop",
                                  credential_id=person.key.credential_id, public_key=person.key.public_key))

    def wanted(self, **changed: Any) -> Dict[str, Any]:
        """A change somebody asks for."""
        return {"task_id": self.ticket.id, "template": "scale-service",
                "params": {"replicas": 6, "service": "payments-api", "tag": "v1.2"}, "resource": "acme/payments",
                "paths": ["deploy/api.yaml"], "pass_if": "< 0.01", "window_seconds": 600,
                "blast_radius": "Payments could run out of database connections.", **changed}

    def ask(self, person: Any, **changed: Any) -> str:
        """``person`` asks for a change; its id."""
        answer = self.client(person).post(CHANGES, json=self.wanted(**changed))
        assert answer.status_code == 201, answer.text
        return answer.json()["change"]["id"]

    def read(self, person: Any, change_id: str) -> Dict[str, Any]:
        """The change as ``person`` sees it."""
        answer = self.client(person).get(f"{CHANGES}/{change_id}")
        assert answer.status_code == 200, answer.text
        return answer.json()["change"]

    def sign(self, person: Any, change_id: str, *, key: Optional[Passkey] = None, payload: Optional[str] = None,
             signed: Optional[str] = None, **wrong: Any) -> Any:
        """``person`` signs, as their browser would. ``signed`` is another text for the passkey to sign instead."""
        key = key or person.key
        text = payload or self.read(person, change_id)["signing"]["payload"] or approval_text(
            self.read(person, change_id), person.pk)
        parts = key.sign(challenge_of(signed or text), **wrong)
        return self.client(person).post(f"{CHANGES}/{change_id}/sign", json={"keyid": key.keyid, "payload": text, **parts})

    def drafted(self, asker: Any, *approvers: Any, risk: str = "low", **changed: Any) -> str:
        """A change asked for by ``asker`` and written out, with ``approvers``' keys known on both sides; its id."""
        self.register(*approvers)
        self.introduce(*approvers, templates=[template(risk=risk)], **changed)
        change_id = self.ask(asker)
        answer = self.draft(change_id, risk)
        assert (answer.status_code, answer.json()) == (200, {"state": "drafted"}), answer.text
        return change_id

    # ── the rows ──────────────────────────────────────────────────────────────

    def row(self, change_id: str) -> Any:
        """The change's own row, fresh."""
        from core.models.change_proposals import ChangeProposal

        self.db.expire_all()
        return self.db.get(ChangeProposal, uuid.UUID(change_id))

    def card(self, change_id: str) -> Any:
        """The change's approval card, fresh."""
        from core.models.approval_grants import ApprovalGrant

        return self.db.get(ApprovalGrant, self.row(change_id).approval_grant_id)

    def audited(self) -> List[str]:
        """What the audit trail gained since the board was set up, oldest first: setting it up leaves rows too."""
        from core.workspaces.audit import AuditLog

        rows = self.db.query(AuditLog).filter(AuditLog.workspace_id == self.ws).order_by(AuditLog.id).all()
        return [row.action for row in rows[self._rows_of_its_own:]]


@pytest.fixture
def db_session(test_engine):
    """The suite's transactional session, joined by SAVEPOINT, so a route's commit stays inside the test."""
    from sqlalchemy.orm import Session

    connection = test_engine.connect()
    transaction = connection.begin()
    session = Session(bind=connection, join_transaction_mode="create_savepoint")
    yield session
    session.close()
    transaction.rollback()
    connection.close()


@pytest.fixture
def board(db_session, monkeypatch) -> Board:
    """A workspace with a ticket, an owner, an editor and an Executor's key."""
    return Board(db_session, monkeypatch)


__all__ = ["CHANGES", "EXAMPLES", "EXECUTOR", "GRANTS", "KEYS", "PRESENT_ONLY", "SITE", "SYNCED", "Board", "Passkey",
           "approval_text", "b64", "board", "db_session", "draft_of", "hello_of", "template"]
