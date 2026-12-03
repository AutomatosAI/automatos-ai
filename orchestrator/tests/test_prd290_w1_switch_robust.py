"""PRD-290 Wave 1 (US-102, US-103) review fixes: switching a module on holds when requests meet or things break.

* Bringing a module in waits for the workspace's agent-count lock before it counts what it adds, and for the
  module's source-row lock before it writes the source rows; a replacement takes the module's lock too (F8).
* A failure the installer or the database raises while bringing it in (a clashing row, a reference it can't
  resolve, a document its check refuses, a bad value) rolls back, is logged with its cause, and refuses the switch
  in a plain sentence: nothing changes (F9).
* A stored document that no longer reads, or that the install no longer holds, refuses switching on and replacing
  a copy, naming the file, where it used to switch on bringing nothing; the Modules row shows nothing of it. A file
  the per-process map drops while it is read is still read once, from what was found (F13).
* Bringing in and replacing, called from inside a running event loop, say so with a ``RuntimeError`` before
  anything is written (F17).
* A Playbook whose agent reference is not ``{"item": <text>}`` (a list, or not an object) is refused naming the
  file, not a crash (F20).

Real Postgres, in a transaction rolled back at the end.
"""
from __future__ import annotations

import asyncio
import logging

import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from config import config
from core.models.module_host import WorkspaceModule
from core.workspaces.audit import AuditLog
from services.marketplace_bundles import module_items
from services.marketplace_bundles.errors import BundleError
from services.module_host import brings, brings_store, bring_guards, entitlement, replacing, switching
from services.module_host.bring_in import BRING_IN, bring_in
from services.module_host.brings import FOREIGN_AGENT, NOT_JSON, Brought
from services.module_host.brings_store import NOT_STORED, brought_or_nothing, stored_brought
from services.module_host.entitlement import ProviderRegistry
from services.module_host.errors import ManifestRefused, shown
from services.module_host.module_defaults import REPLACING, DefaultRefused
from services.module_host.packages import Actor, manifest_of
from services.package_installer import PackageInstallError
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd290_w1_brings as b

WATCH_FILE = "parts/crew/watchkeeper.json"
COUNT_KEY = "agent-limit:{ws}"
HELD = text("""
    SELECT count(*) FROM pg_locks
    WHERE locktype = 'advisory' AND pid = pg_backend_pid() AND granted
      AND objsubid = :subid AND classid::text::bigint = :classid AND objid::text::bigint = :objid
""")

CORRUPT = text("UPDATE module_packages SET files = jsonb_set(files, ARRAY[CAST(:path AS text)], "
               "to_jsonb(CAST(:t AS text))) WHERE module_id = :m")


@pytest.fixture
def db(test_engine, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "AUTOMATOS_VERSION", "dev")
    monkeypatch.setattr(entitlement, "REGISTRY", ProviderRegistry())
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()


@pytest.fixture
def ws(db):
    ws = h.workspace(db)
    b.auto(db, ws)
    db.commit()
    return ws


@pytest.fixture
def crew(db, ws):
    module = b.crew()
    module.package = b.add(db, ws, module)
    module.actor = Actor(workspace_id=ws, user_id=None)
    return module


def _on(db, crew):
    return switching.switch_on(db, crew.actor, crew.package, [])


def _nothing_changed(db, ws, crew):
    db.expire_all()
    choice = db.get(WorkspaceModule, (ws, crew.id))
    assert choice is None or not choice.is_on
    assert b.copies(db, ws, crew.id) == {}
    assert db.query(AuditLog).filter(AuditLog.resource_id == crew.id,
                                     AuditLog.action == switching.SWITCHED_ON).count() == 0


def _unreadable(db, crew) -> None:
    """The crew's stored agent document no longer reads, and this process has not read it before."""
    brings.brought_cache.clear()
    db.execute(CORRUPT, {"path": WATCH_FILE, "t": "not a bundle", "m": crew.id})
    db.commit()


def _hashed(db, key: str) -> int:
    return db.execute(text("SELECT hashtext(:key)"), {"key": key}).scalar()


def _holds_keyed(db, namespace: int, key: str) -> bool:
    """Whether this session holds ``pg_advisory_xact_lock(namespace, hashtext(key))``."""
    objid = _hashed(db, key) & 0xFFFFFFFF
    return db.execute(HELD, {"subid": 2, "classid": namespace, "objid": objid}).scalar() == 1


def _holds_one_key(db, key: str) -> bool:
    """Whether this session holds ``pg_advisory_xact_lock(hashtext(key))`` (one bigint key)."""
    whole = _hashed(db, key) & 0xFFFFFFFFFFFFFFFF
    return db.execute(HELD, {"subid": 1, "classid": whole >> 32, "objid": whole & 0xFFFFFFFF}).scalar() == 1


# --------------------------------------------------------------------------- F8: the locks


def test_bringing_in_holds_the_workspace_agent_count_and_the_module_source_rows(db, ws, crew):
    assert not _holds_one_key(db, COUNT_KEY.format(ws=ws))
    _on(db, crew)
    assert _holds_one_key(db, COUNT_KEY.format(ws=ws))
    assert _holds_keyed(db, bring_guards.MODULE_SOURCES_LOCK_NAMESPACE, crew.id)


def test_a_replacement_takes_the_module_source_row_lock_before_it_writes(db, ws, crew, monkeypatch):
    _on(db, crew)
    files = b.crew_files(crew.ids.watch, crew.ids.mate, crew.ids.playbook, agent_version="1.1.0",
                         watch_description="Keeps the watch and hands it over.")
    b.add(db, ws, crew, files=files, manifest=b.item_manifest(crew.id, files, version="0.2.0"))
    held = []
    real = replacing.hold_module_sources
    monkeypatch.setattr(replacing, "hold_module_sources", lambda session, mid: (held.append(mid), real(session, mid)))
    replacing.replace_with_default(db, crew.actor, crew.id, "agent", crew.ids.watch)
    assert held == [crew.id]


# --------------------------------------------------------------------------- F9: failures while bringing in


@pytest.mark.parametrize("failure", [
    IntegrityError("INSERT INTO agents", {}, Exception("duplicate key")),
    PackageInstallError("the agent ref could not be resolved"),
    BundleError("schema", "the document is not a bundle"),
    ValueError("a value the installer could not use"),
])
def test_a_failure_while_bringing_in_refuses_plainly_logs_it_and_changes_nothing(db, ws, crew, monkeypatch, caplog,
                                                                                failure):
    def fails(*_args, **_kwargs):
        raise failure

    monkeypatch.setattr(switching, "bring_in", fails)
    with caplog.at_level(logging.ERROR, logger=switching.logger.name):
        with pytest.raises(switching.SwitchRefused) as refused:
            _on(db, crew)
    assert refused.value.message == switching.NOT_BROUGHT.format(module=crew.id)
    assert any(record.exc_info and record.exc_info[1] is failure for record in caplog.records)
    _nothing_changed(db, ws, crew)


# --------------------------------------------------------------------------- F13: a stored document that no longer reads


def test_a_stored_document_that_no_longer_reads_refuses_switching_on_naming_the_file(db, ws, crew):
    _unreadable(db, crew)
    with pytest.raises(switching.SwitchRefused) as refused:
        _on(db, crew)
    assert refused.value.message == switching.CANNOT_BRING.format(
        module=crew.id, reason=NOT_JSON.format(path=shown(WATCH_FILE)))
    _nothing_changed(db, ws, crew)
    assert brought_or_nothing(db, crew.package, manifest_of(crew.package)) == ()  # the row shows nothing of it


def test_a_stored_document_the_install_no_longer_holds_refuses_switching_on(db, ws, crew):
    brings.brought_cache.clear()
    db.execute(text("UPDATE module_packages SET files = files - CAST(:path AS text) WHERE module_id = :m"),
               {"path": WATCH_FILE, "m": crew.id})
    db.commit()
    with pytest.raises(ManifestRefused) as refused:
        stored_brought(db, crew.package, manifest_of(crew.package))
    assert refused.value.message == NOT_STORED.format(path=shown(WATCH_FILE))
    with pytest.raises(switching.SwitchRefused):
        _on(db, crew)
    _nothing_changed(db, ws, crew)


def test_a_file_the_map_drops_while_it_is_read_is_still_read(db, crew, monkeypatch):
    """The map answers each file once (as when another request fills it meanwhile and drops these)."""
    real = brings.brought_cache
    asked = set()

    class Dropping:
        def get(self, key):
            if key in asked:
                return None
            asked.add(key)
            return real.get(key)

        def put(self, key, value):
            real.put(key, value)

    monkeypatch.setattr(brings, "brought_cache", Dropping())
    monkeypatch.setattr(brings_store, "brought_cache", Dropping())
    read = stored_brought(db, crew.package, manifest_of(crew.package))
    assert [item.name for item in read] == ["Watchkeeper", "Mate", "Morning watch", "watch-handover"]


def test_a_replacement_refuses_a_stored_document_that_no_longer_reads(db, ws, crew):
    _on(db, crew)
    _unreadable(db, crew)
    with pytest.raises(DefaultRefused) as refused:
        replacing.replace_with_default(db, crew.actor, crew.id, "agent", crew.ids.watch)
    assert refused.value.message == replacing.CANNOT_READ.format(
        module=crew.id, reason=NOT_JSON.format(path=shown(WATCH_FILE)))


# --------------------------------------------------------------------------- F17: never inside a running loop


def test_bringing_in_inside_a_running_loop_says_so_and_writes_nothing(db, ws, crew):
    brought = stored_brought(db, crew.package, manifest_of(crew.package))

    async def inside():
        bring_in(db, ws, None, crew.id, brought)

    with pytest.raises(RuntimeError) as raised:
        asyncio.run(inside())
    assert str(raised.value) == bring_guards.LOOP_RUNNING.format(what=BRING_IN)
    assert module_items.source_agents(db, crew.id) == {}


def test_replacing_inside_a_running_loop_says_so(db, crew):
    async def inside():
        replacing.replace_with_default(db, crew.actor, crew.id, "agent", crew.ids.watch)

    with pytest.raises(RuntimeError) as raised:
        asyncio.run(inside())
    assert str(raised.value) == bring_guards.LOOP_RUNNING.format(what=REPLACING)


def test_run_without_a_loop_runs_from_sync_code_and_never_makes_the_coroutine_inside_one():
    async def answer():
        return 42

    assert bring_guards.run_without_a_loop("A test", answer) == 42
    made = []

    async def inside():
        bring_guards.run_without_a_loop("A test", lambda: made.append(1) or answer())

    with pytest.raises(RuntimeError):
        asyncio.run(inside())
    assert made == []


# --------------------------------------------------------------------------- F20: a Playbook's odd agent reference


@pytest.mark.parametrize("refs", [{"a1": {"item": ["not", "hashable"]}}, {"a1": "an id, not an object"},
                                  {"a1": {"item": {"nested": "object"}}}, ["a list of agents"]])
def test_a_playbook_agent_reference_of_another_shape_is_refused_naming_the_file(refs):
    playbook = Brought(path="parts/crew/morning-watch.json", kind="playbook", name="Morning watch", key="p1",
                       document={"playbook": {"agents": refs}})
    with pytest.raises(ManifestRefused) as refused:
        brings._check_playbook_agents(playbook, frozenset({"a" * 32}))
    assert refused.value.code == "item"
    assert shown("parts/crew/morning-watch.json") in refused.value.message
    assert refused.value.message.startswith(FOREIGN_AGENT.split("{path}")[0])
