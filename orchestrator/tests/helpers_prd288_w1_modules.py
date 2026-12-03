"""Shared helpers for the PRD-288 Wave 1 tests: manifests built in code, and the people who ask.

* ``manifest(...)`` builds a module's ``module.json`` the way §4.2 and §9.1 describe it, on the
  Marketplace's bundle envelope. ``data_part`` computes each file's sha256 from its text, so no test
  types a digest. ``files_of`` gives the files a package carries for a manifest's data parts.
  ``built_in_part`` lists its pages (§10.4, Wave 2): one by default (``page()``), or a test's own.
* ``savepoint_session`` is the suite's transactional session joined by SAVEPOINT (as
  ``test_prd266_mobile_devices_routes.py`` does): the host's writes commit, which then only releases
  a savepoint, and the outer transaction is rolled back at the end.
* ``member``, ``operator``, ``system_admin`` and ``server_key`` stand in for the request context of
  each kind of caller.
"""
from __future__ import annotations

import hashlib
import uuid
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence

from sqlalchemy import text

NAMESPACE = "acme"
CORE_RANGE = ">=0.1.0"
VERSION = "0.1.0"
SCOPES = ("tasks:write",)


def sha256(body: str) -> str:
    """The sha256 a manifest lists for a file of text ``body``."""
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def module_id(slug: Optional[str] = None, namespace: str = NAMESPACE) -> str:
    """A module id no other test uses: ``<namespace>.<slug>``."""
    return f"{namespace}.{slug or 'm' + uuid.uuid4().hex[:12]}"


def data_part(socket: str, files: Mapping[str, str], needs: Sequence[str] = ()) -> Dict[str, Any]:
    """A data part listing ``files`` (path to text), each with the sha256 of its text."""
    part: Dict[str, Any] = {"socket": socket, "form": "data",
                            "files": [{"path": path, "sha256": sha256(body)} for path, body in files.items()]}
    if needs:
        part["needs"] = list(needs)
    return part


def service_part(slug: str = "worker") -> Dict[str, Any]:
    """A service part: the module's own program, its chart and its images. It lists no files."""
    return {"socket": "service", "form": "service", "chart": f"charts/{slug}",
            "images": [f"registry.example.com/acme/{slug}:0.1.0"]}


def page(page_id: str = "overview", path: str = "", label: str = "Overview", menu: bool = True) -> Dict[str, Any]:
    """A page a built-in screens part lists (§10.4): by default the module's own page, in the menu."""
    return {"id": page_id, "path": path, "label": label, "menu": menu}


def built_in_part(pages: Optional[Sequence[Mapping[str, Any]]] = None) -> Dict[str, Any]:
    """A built-in screens part: code compiled into core. It lists ``pages``, by default one (``page()``)."""
    listed = [page()] if pages is None else [dict(item) for item in pages]
    return {"socket": "screens", "form": "built-in", "pages": listed}


RECORDS = {"records.json": '{"format": "automatos-records/v1", "types": []}'}
SCREENS = {"screens.json": '{"pages": []}'}


def manifest(mid: str, *, parts: Optional[Iterable[Dict[str, Any]]] = None, needs: Sequence[str] = (),
             optional: Sequence[str] = (), permissions: Optional[Sequence[str]] = None,
             scopes: Sequence[str] = SCOPES, core: str = CORE_RANGE, version: str = VERSION,
             name: str = "Example") -> Dict[str, Any]:
    """A module's manifest; by default two data parts (records and screens) and read and manage keys."""
    keys = [f"{mid}:read", f"{mid}:manage"] if permissions is None else list(permissions)
    return {
        "bundle": 1, "type": "module", "externalId": uuid.uuid4().hex, "version": version, "name": name,
        "description": "One sentence a person reads on the Modules screen.", "category": "operations",
        "icon": "box", "tags": [], "publisher": {"name": "Acme"},
        "module": {
            "schema": "automatos-module/v1", "id": mid,
            "needs": {"core": core, "modules": list(needs), "optional": list(optional)},
            "parts": list(parts) if parts is not None else [data_part("records", RECORDS),
                                                            data_part("screens", SCREENS)],
            "permissions": keys, "scopes": list(scopes),
        },
    }


def files_of(raw: Mapping[str, Any], texts: Mapping[str, str]) -> Dict[str, str]:
    """The files a package carries for ``raw``: each listed path's text from ``texts``."""
    listed = [f["path"] for part in raw["module"]["parts"] for f in part.get("files", [])]
    return {path: texts[path] for path in listed}


ALL_TEXTS = {**RECORDS, **SCREENS}


# --------------------------------------------------------------------------- the database


def savepoint_session(test_engine):
    """A session joined by SAVEPOINT; yields ``(session, finish)``: call ``finish()`` at teardown."""
    from sqlalchemy.orm import Session

    connection = test_engine.connect()
    transaction = connection.begin()
    session = Session(bind=connection, join_transaction_mode="create_savepoint")

    def finish() -> None:
        session.close()
        transaction.rollback()
        connection.close()

    return session, finish


def workspace(db) -> uuid.UUID:
    """A new workspace row, committed (in the savepoint session, a savepoint released)."""
    ws = uuid.uuid4()
    db.execute(text("INSERT INTO workspaces (id, name) VALUES (CAST(:id AS uuid), 'prd288-w1')"), {"id": str(ws)})
    db.commit()
    return ws


def person(db) -> tuple:
    """A users row with a Clerk id: ``(pk, email, clerk_user_id)``."""
    tag = uuid.uuid4().hex[:12]
    email, clerk_id = f"prd288-{tag}@t.test", f"user_prd288{tag}"
    pk = db.execute(text("INSERT INTO users (username, email, is_active, clerk_user_id) "
                         "VALUES (:u, :e, true, :c) RETURNING id"),
                    {"u": f"prd288-{tag}", "e": email, "c": clerk_id}).scalar()
    db.commit()
    return pk, email, clerk_id


def member(db, ws, role: Optional[str], system_role: str = "user"):
    """A Clerk caller in ``ws``, with a ``workspace_members`` row when ``role``: ``(ctx, pk)``."""
    from core.auth.dependencies import RequestContext, UserContext

    pk, email, clerk_id = person(db)
    if role:
        db.execute(text("INSERT INTO workspace_members (workspace_id, user_id, role, is_active) "
                        "VALUES (CAST(:ws AS uuid), :user, :role, TRUE)"), {"ws": str(ws), "user": pk, "role": role})
        db.commit()
    user = UserContext(id=clerk_id, email=email, clerk_user_id=clerk_id, system_role=system_role)
    return RequestContext(workspace_id=ws, user=user, auth_type="clerk"), pk


def operator(db, ws):
    """The anonymous local operator (hybrid's local lane): super admin, its pk on raw_claims."""
    from core.auth.dependencies import RequestContext, UserContext

    pk, email, _ = person(db)
    user = UserContext(id=email, email=email, system_role="super_admin",
                       raw_claims={"source": "local_operator", "user_id": pk})
    return RequestContext(workspace_id=ws, user=user, auth_type="anonymous")


def server_key(ws):
    """A request made with a workspace's server key (the sdk_key lane: system role ``service``)."""
    from core.auth.dependencies import RequestContext, UserContext

    user = UserContext(id="sdk-key", email=None, system_role="service")
    return RequestContext(workspace_id=ws, user=user, auth_type="sdk_key", api_key_id=str(uuid.uuid4()))
