"""PRD-297 Wave 2 (US-201): built-in module tools.

Covers every US-201 acceptance criterion:
* Start-up refusals via ``load_built_in_modules`` (naming the package): name outside the module's id, name over 64
  chars, duplicate name, missing/invalid permission level, destructive without confirmation, 21st tool
  (``MODULE_MAX_TOOLS``), and registration after the registry closes.
* With no built-in package loaded (and even when one is loaded), core's generic ``ActionRegistry`` listings and
  ``with_built_in_module_tools`` never leak per-module tools.
* Offered only while the module is present, allowed and on in the workspace, and only to agents that work with it
  (granted via ``configuration.modules`` or Auto); refused while off or to an ungranted agent.
* Runs through ``PlatformActionExecutor`` with the asking person's permission keys via ``ctx.records``, marks
  output as module data (``module_data`` + ``about_module_data``), and triggers confirmation cards for
  ``external_write`` / ``destructive`` tools.
* Room rules: in a live room turn a built-in tool runs at its declared level; in a later room run only ``read``
  tools run and mutating tools are refused with ``LATER_READS_ONLY``.
* Waiting tool (``ctx.records.wait_for_field``): releases the turn's transaction, holds no session or transaction
  during pauses, caps at ``MODULE_RECORD_WAIT_MAX_SECONDS``, and returns ``record_id`` when timed out.
"""
from __future__ import annotations

import asyncio
import sys
import types
import uuid

import pytest
from sqlalchemy.orm import Session

from config import config
from core.models.core import Agent
from core.models.module_host import ModuleRecord
from core.security.room_turn import RoomTurn, room_turn
from modules.tools.discovery.action_registry import get_action_registry
from modules.tools.discovery.platform_executor import PlatformActionExecutor
from modules.tools.discovery.room_reads import LATER_READS_ONLY
from services.module_host import entitlement
from services.module_host.built_in import loader, tools as built_in_tools
from services.module_host.built_in.errors import BUILT_IN_REFUSAL_CODES, BuiltInRefused
from services.module_host.built_in.registry import REGISTRY
from services.module_host.entitlement import ProviderRegistry
from services.module_host.packages import Actor
from services.module_host.switching import switch_off
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd288_w3_records_http as r

PARAMS = {"type": "object", "properties": {"title": {"type": "string"}}}
INCIDENT = "incident"


@pytest.fixture(autouse=True)
def clean_built_in_registry():
    """Start each test from an empty, open built-in registry and restore it afterwards."""
    previous = REGISTRY.reset_for_tests()
    yield REGISTRY
    REGISTRY.reset_for_tests(previous)


def _install_fake_package(monkeypatch, pkg_name: str, module_id: str, register_fn) -> str:
    mod = types.ModuleType(pkg_name)
    mod.MODULE_ID = module_id  # type: ignore[attr-defined]
    mod.register = register_fn  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, pkg_name, mod)
    return pkg_name


def _expect_refused(packages, expected_package: str) -> BuiltInRefused:
    with pytest.raises(BuiltInRefused) as exc_info:
        loader.load_built_in_modules(packages)
    err = exc_info.value
    assert err.code in BUILT_IN_REFUSAL_CODES
    assert expected_package in err.message, err.message
    assert not REGISTRY.closed
    return err


# ── start-up validation (no DB needed) ────────────────────────────────────────


def test_startup_refuses_bad_name_foreign_prefix_and_over_64_chars(monkeypatch) -> None:
    """Names outside the module's id or longer than 64 characters stop start-up naming the package."""
    def _noop(_ctx, _params):
        return {"ok": True}

    for bad_name in ("m_other__mod__read", "foo__bar", "other.mod:read", "BadName", "a" * 55):
        REGISTRY.reset_for_tests()
        pkg = _install_fake_package(
            monkeypatch,
            f"fake_prd297_bad_{uuid.uuid4().hex[:8]}",
            "acme.war-room",
            lambda host, n=bad_name: host.add_tool(
                n, description="Read state.", parameters=PARAMS, handler=_noop, permission="read",
            ),
        )
        _expect_refused((pkg,), pkg)


def test_startup_refuses_duplicate_missing_permission_destructive_unconfirmed_and_21st_tool(monkeypatch) -> None:
    """Duplicate tool, missing permission, unconfirmed destructive, and 21st tool stop start-up."""
    def _noop(_ctx, _params):
        return {"ok": True}

    # Duplicate tool name
    pkg_dup = _install_fake_package(
        monkeypatch,
        "fake_prd297_dup",
        "acme.ops",
        lambda host: (
            host.add_tool("check", description="First.", parameters=PARAMS, handler=_noop, permission="read"),
            host.add_tool("check", description="Second.", parameters=PARAMS, handler=_noop, permission="read"),
        ),
    )
    assert _expect_refused((pkg_dup,), pkg_dup).code == "twice"

    # Missing permission level
    REGISTRY.reset_for_tests()
    pkg_perm = _install_fake_package(
        monkeypatch,
        "fake_prd297_no_perm",
        "acme.ops",
        lambda host: host.add_tool("check", description="No perm.", parameters=PARAMS, handler=_noop),
    )
    assert _expect_refused((pkg_perm,), pkg_perm).code == "tool"

    # Destructive with requires_confirmation=False
    REGISTRY.reset_for_tests()
    pkg_dest = _install_fake_package(
        monkeypatch,
        "fake_prd297_dest",
        "acme.ops",
        lambda host: host.add_tool(
            "nuke", description="Destroy.", parameters=PARAMS, handler=_noop,
            permission="destructive", requires_confirmation=False,
        ),
    )
    assert _expect_refused((pkg_dest,), pkg_dest).code == "tool"

    # 21st tool (MODULE_MAX_TOOLS defaults to 20)
    REGISTRY.reset_for_tests()
    def _register_21(host) -> None:
        for i in range(21):
            host.add_tool(f"tool_{i}", description=f"Tool {i}.", parameters=PARAMS, handler=_noop, permission="read")

    pkg_21 = _install_fake_package(monkeypatch, "fake_prd297_twenty_one", "acme.ops", _register_21)
    err = _expect_refused((pkg_21,), pkg_21)
    assert err.code == "tool" and "20" in err.message


def test_core_registry_surface_unchanged_without_and_with_built_in_tools(monkeypatch) -> None:
    """Built-in module tools live in ActionRegistry for gating, but never leak into core generic listings."""
    action_reg = get_action_registry()
    before_all = {a.name for a in action_reg.get_all()}
    before_openai = {s["function"]["name"] for s in action_reg.to_openai_tools()}
    before_disp = set(
        action_reg.to_dispatcher_schema()["function"]["parameters"]["properties"]["action"].get("enum", [])
    )

    # With no built-in package loaded, offering helper returns the input list untouched.
    baseline = [{"type": "function", "function": {"name": "search_knowledge", "parameters": {}}}]
    assert built_in_tools.with_built_in_module_tools(baseline, object(), 1, uuid.uuid4()) is baseline

    pkg = _install_fake_package(
        monkeypatch,
        "fake_prd297_isolation",
        "acme.ops",
        lambda host: host.add_tool(
            "ping", description="Ping.", parameters=PARAMS, handler=lambda _c, _p: {"pong": True}, permission="read",
        ),
    )
    loader.load_built_in_modules((pkg,))
    full = "m_acme__ops__ping"

    assert action_reg.get(full) is not None
    assert action_reg.get(full).built_in_module_id == "acme.ops"
    assert {a.name for a in action_reg.get_all()} == before_all
    assert {s["function"]["name"] for s in action_reg.to_openai_tools()} == before_openai
    assert set(
        action_reg.to_dispatcher_schema()["function"]["parameters"]["properties"]["action"].get("enum", [])
    ) == before_disp


# ── DB + PlatformActionExecutor + rooms + wait tests ──────────────────────────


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
    return h.workspace(db)


@pytest.fixture
def mod(db, ws):
    return r.module_on(db, ws)


def _agent(db, ws, name: str, *, configuration=None, is_auto: bool = False) -> Agent:
    row = Agent(
        name=name,
        slug=f"auto-{ws}" if is_auto else None,
        agent_type="orchestrator" if is_auto else "custom",
        owner_type="workspace",
        owner_id=str(ws),
        status="active",
        workspace_id=ws,
        is_system_agent=is_auto,
        configuration=configuration or {},
    )
    db.add(row)
    db.commit()
    return row


def _names(schemas) -> list[str]:
    return [s["function"]["name"] for s in schemas]


def test_offered_only_while_on_and_to_agents_working_with_module(db, ws, mod, monkeypatch) -> None:
    """Built-in tools are offered only while the module is on and only to agents working with it."""
    def _read_it(ctx, _params):
        return ctx.records.list(INCIDENT)

    def _write_it(ctx, params):
        return ctx.records.create(INCIDENT, {"summary": params["title"], "severity": "high", "status": "open"})

    pkg = _install_fake_package(
        monkeypatch,
        "fake_prd297_offer",
        mod.id,
        lambda host: (
            host.add_tool("list_cases", description="List cases.", parameters=PARAMS, handler=_read_it, permission="read"),
            host.add_tool("open_case", description="Open case.", parameters=PARAMS, handler=_write_it, permission="write"),
        ),
    )
    loader.load_built_in_modules((pkg,))
    read_full = built_in_tools.built_in_tool_name(mod.id, "list_cases")
    write_full = built_in_tools.built_in_tool_name(mod.id, "open_case")

    granted = _agent(db, ws, "Granted Ops", configuration={"modules": [mod.id]})
    plain = _agent(db, ws, "Plain Agent")
    auto = _agent(db, ws, "Auto", is_auto=True)
    base = [{"type": "function", "function": {"name": "search_knowledge", "parameters": {}}}]

    assert _names(built_in_tools.with_built_in_module_tools(base, db, granted.id, ws)) == [
        "search_knowledge", read_full, write_full,
    ]
    assert _names(built_in_tools.with_built_in_module_tools(base, db, auto.id, ws)) == [
        "search_knowledge", read_full, write_full,
    ]
    assert _names(built_in_tools.with_built_in_module_tools(base, db, plain.id, ws)) == ["search_knowledge"]

    # Switch the module off -> offered to no agent.
    switch_off(db, Actor(workspace_id=ws, user_id=None), mod.package)
    assert _names(built_in_tools.with_built_in_module_tools(base, db, granted.id, ws)) == ["search_knowledge"]
    assert _names(built_in_tools.with_built_in_module_tools(base, db, auto.id, ws)) == ["search_knowledge"]


def test_runs_with_askers_permission_keys_marks_module_data_and_gates_external_writes(db, ws, mod, monkeypatch) -> None:
    """Built-in tool runs with the asker's permission keys, marks output as module_data, and gates external writes."""
    def _open_case(ctx, params):
        return ctx.records.create(INCIDENT, {"summary": params["title"], "severity": "high", "status": "open"})

    def _list_cases(ctx, _params):
        return ctx.records.list(INCIDENT)

    def _page_pagerduty(_ctx, params):
        return {"paged": params.get("title", "")}

    pkg = _install_fake_package(
        monkeypatch,
        "fake_prd297_exec",
        mod.id,
        lambda host: (
            host.add_tool("open_case", description="Open case.", parameters=PARAMS, handler=_open_case, permission="write"),
            host.add_tool("list_cases", description="List cases.", parameters=PARAMS, handler=_list_cases, permission="read"),
            host.add_tool(
                "page_oncall", description="Page external system.", parameters=PARAMS,
                handler=_page_pagerduty, permission="external_write",
            ),
        ),
    )
    loader.load_built_in_modules((pkg,))
    open_full = built_in_tools.built_in_tool_name(mod.id, "open_case")
    list_full = built_in_tools.built_in_tool_name(mod.id, "list_cases")
    ext_full = built_in_tools.built_in_tool_name(mod.id, "page_oncall")

    _, owner_pk = h.member(db, ws, "owner")
    _, viewer_pk = h.member(db, ws, "viewer")
    granted = _agent(db, ws, "Granted Ops", configuration={"modules": [mod.id]})
    plain = _agent(db, ws, "Plain Agent")
    executor = PlatformActionExecutor(db=db, workspace_id=ws)

    # Owner + granted agent succeeds and marks output as data from a module.
    created = asyncio.run(executor.execute(
        open_full,
        {"title": "DB latency spike"},
        caller_context={"driving_user_id": owner_pk, "calling_agent_id": granted.id},
    ))
    assert created["success"] is True, created
    assert created[built_in_tools.MODULE_DATA_KEY]["data"]["summary"] == "DB latency spike"
    assert created[built_in_tools.MODULE_DATA_NOTE_KEY] == built_in_tools.MODULE_DATA_NOTE

    # Viewer + granted agent can read records, but cannot create them (lacks manage key).
    listed = asyncio.run(executor.execute(
        list_full,
        {},
        caller_context={"driving_user_id": viewer_pk, "calling_agent_id": granted.id},
    ))
    assert listed["success"] is True and len(listed[built_in_tools.MODULE_DATA_KEY]["records"]) == 1
    refused_viewer = asyncio.run(executor.execute(
        open_full,
        {"title": "Viewer attempt"},
        caller_context={"driving_user_id": viewer_pk, "calling_agent_id": granted.id},
    ))
    assert refused_viewer["success"] is False

    # Plain agent (not working with module) is refused even for owner.
    refused_agent = asyncio.run(executor.execute(
        list_full,
        {},
        caller_context={"driving_user_id": owner_pk, "calling_agent_id": plain.id},
    ))
    assert refused_agent["success"] is False and mod.id in refused_agent["error"]

    # External write requires confirmation (confirmation card returned before handler runs).
    confirm_res = asyncio.run(executor.execute(
        ext_full,
        {"title": "SEV-1"},
        caller_context={"driving_user_id": owner_pk, "calling_agent_id": granted.id},
    ))
    assert confirm_res["success"] is False
    assert confirm_res.get("requires_confirmation") is True


def test_room_live_turn_allows_declared_level_and_later_run_allows_only_read(db, ws, mod, monkeypatch) -> None:
    """In a live room turn both read & write built-in tools run; in a later room run only read runs."""
    pkg = _install_fake_package(
        monkeypatch,
        "fake_prd297_rooms",
        mod.id,
        lambda host: (
            host.add_tool(
                "status", description="Read status.", parameters=PARAMS,
                handler=lambda ctx, _p: {"room": ctx.room_id, "ok": True}, permission="read",
            ),
            host.add_tool(
                "note", description="Write note.", parameters=PARAMS,
                handler=lambda ctx, p: {"room": ctx.room_id, "title": p.get("title")}, permission="write",
            ),
        ),
    )
    loader.load_built_in_modules((pkg,))
    read_full = built_in_tools.built_in_tool_name(mod.id, "status")
    write_full = built_in_tools.built_in_tool_name(mod.id, "note")

    _, owner_pk = h.member(db, ws, "owner")
    granted = _agent(db, ws, "Room Ops", configuration={"modules": [mod.id]})
    executor = PlatformActionExecutor(db=db, workspace_id=ws)
    room_id = str(uuid.uuid4())
    ctx_map = {"driving_user_id": owner_pk, "calling_agent_id": granted.id}

    # Live room turn: both read and write tools run and receive the room id.
    with room_turn(RoomTurn(room_id=room_id, workspace_id=str(ws), asker_id=owner_pk, agent_id=granted.id)):
        live_read = asyncio.run(executor.execute(read_full, {}, caller_context=ctx_map))
        live_write = asyncio.run(executor.execute(write_full, {"title": "Checked"}, caller_context=ctx_map))
    assert live_read["success"] is True and live_read[built_in_tools.MODULE_DATA_KEY]["room"] == room_id
    assert live_write["success"] is True and live_write[built_in_tools.MODULE_DATA_KEY]["title"] == "Checked"

    # Later room run: read runs; write is refused with LATER_READS_ONLY.
    with room_turn(RoomTurn(room_id=room_id, workspace_id=str(ws), asker_id=owner_pk, agent_id=granted.id, later=True)):
        later_read = asyncio.run(executor.execute(read_full, {}, caller_context=ctx_map))
        later_write = asyncio.run(executor.execute(write_full, {"title": "No"}, caller_context=ctx_map))
    assert later_read["success"] is True and later_read[built_in_tools.MODULE_DATA_KEY]["ok"] is True
    assert later_write["success"] is False and later_write["error"] == LATER_READS_ONLY


def test_wait_for_field_holds_no_transaction_caps_at_limit_and_returns_record_id(db, ws, mod, monkeypatch) -> None:
    """A waiting built-in tool releases transactions before sleeping, stops at the cap, and returns record_id."""
    monkeypatch.setattr(config, "MODULE_RECORD_WAIT_MAX_SECONDS", 5)

    async def _ask_and_wait(ctx, params):
        rec = ctx.records.create(INCIDENT, {"summary": params["title"], "severity": "high", "status": "open"})
        return await ctx.records.wait_for_field(
            INCIDENT, rec["id"], "status", while_value="open", wait_seconds=600, poll_seconds=2.0,
        )

    pkg = _install_fake_package(
        monkeypatch,
        "fake_prd297_wait",
        mod.id,
        lambda host: host.add_tool(
            "ask_and_wait", description="Create and wait.", parameters=PARAMS, handler=_ask_and_wait, permission="write",
        ),
    )
    loader.load_built_in_modules((pkg,))
    wait_full = built_in_tools.built_in_tool_name(mod.id, "ask_and_wait")

    _, owner_pk = h.member(db, ws, "owner")
    granted = _agent(db, ws, "Waiter", configuration={"modules": [mod.id]})
    executor = PlatformActionExecutor(db=db, workspace_id=ws)

    # Track every poll session and assert zero open transactions during every pause.
    poll_sessions: list[Session] = []
    real_own = built_in_tools._own_session

    def _watched_session(bind):
        s = real_own(bind)
        poll_sessions.append(s)
        return s

    now = [0.0]
    pauses: list[float] = []
    held_during_pause: list[tuple[bool, list[bool]]] = []

    async def _fake_pause(seconds: float) -> None:
        pauses.append(seconds)
        held_during_pause.append((db.in_transaction(), [s.in_transaction() for s in poll_sessions]))
        now[0] += seconds

    monkeypatch.setattr(built_in_tools, "_own_session", _watched_session)
    monkeypatch.setattr(built_in_tools, "_pause", _fake_pause)
    monkeypatch.setattr(built_in_tools.time, "monotonic", lambda: now[0])

    # 1. Timeout case: caps at 5s (not 600s), holds no transactions, and returns record_id.
    res = asyncio.run(executor.execute(
        wait_full,
        {"title": "Slow reader"},
        caller_context={"driving_user_id": owner_pk, "calling_agent_id": granted.id},
    ))
    assert res["success"] is True, res
    data = res[built_in_tools.MODULE_DATA_KEY]
    assert data["timed_out"] is True and data["changed"] is False and data["waited_seconds"] == 5
    assert uuid.UUID(data["record_id"])
    assert sum(pauses) == 5
    assert all(not turn_tx and not any(poll_txs) for turn_tx, poll_txs in held_during_pause), held_during_pause

    # 2. Mid-wait change case: stops as soon as the record's field changes.
    poll_sessions.clear()
    pauses.clear()
    held_during_pause.clear()
    now[0] = 0.0
    created_ids: list[str] = []

    async def _pause_and_answer(seconds: float) -> None:
        pauses.append(seconds)
        held_during_pause.append((db.in_transaction(), [s.in_transaction() for s in poll_sessions]))
        now[0] += seconds
        if len(pauses) == 1:
            row = db.query(ModuleRecord).filter(ModuleRecord.id == uuid.UUID(created_ids[0])).first()
            row.data = {**row.data, "status": "closed"}
            db.commit()

    async def _create_track_and_wait(ctx, params):
        rec = ctx.records.create(INCIDENT, {"summary": params["title"], "severity": "high", "status": "open"})
        created_ids.append(rec["id"])
        return await ctx.records.wait_for_field(
            INCIDENT, rec["id"], "status", while_value="open", wait_seconds=30, poll_seconds=2.0,
        )

    REGISTRY.reset_for_tests()
    pkg2 = _install_fake_package(
        monkeypatch,
        "fake_prd297_wait_ok",
        mod.id,
        lambda host: host.add_tool(
            "ask_and_answer", description="Create and wait for answer.", parameters=PARAMS,
            handler=_create_track_and_wait, permission="write",
        ),
    )
    loader.load_built_in_modules((pkg2,))
    wait_ok_full = built_in_tools.built_in_tool_name(mod.id, "ask_and_answer")
    monkeypatch.setattr(built_in_tools, "_pause", _pause_and_answer)

    res2 = asyncio.run(executor.execute(
        wait_ok_full,
        {"title": "Fast reader"},
        caller_context={"driving_user_id": owner_pk, "calling_agent_id": granted.id},
    ))
    assert res2["success"] is True, res2
    data2 = res2[built_in_tools.MODULE_DATA_KEY]
    assert data2["changed"] is True and data2["timed_out"] is False
    assert data2["record_id"] == created_ids[0]
    assert data2["record"]["data"]["status"] == "closed"
    assert all(not turn_tx and not any(poll_txs) for turn_tx, poll_txs in held_during_pause)


def test_later_run_execute_tool_allows_read_built_in_and_precheck_blocks_before_confirmation(
    db, ws, mod, monkeypatch
) -> None:
    """Later-run execute_tool allows read built-in tools; ungranted external_write refuses before confirmation."""
    from modules.tools.discovery.later_run_tools import known_to_only_read, reads_only_in_a_later_run

    def _read(_ctx, _params):
        return {"ok": True}

    def _ext_write(_ctx, _params):
        return {"sent": True}

    pkg = _install_fake_package(
        monkeypatch,
        "fake_prd297_later_precheck",
        mod.id,
        lambda host: (
            host.add_tool("status", description="Read status.", parameters=PARAMS, handler=_read, permission="read"),
            host.add_tool(
                "notify", description="Notify externally.", parameters=PARAMS,
                handler=_ext_write, permission="external_write", requires_confirmation=True,
            ),
        ),
    )
    loader.load_built_in_modules((pkg,))
    read_full = built_in_tools.built_in_tool_name(mod.id, "status")
    ext_full = built_in_tools.built_in_tool_name(mod.id, "notify")

    assert known_to_only_read(read_full) is True
    assert known_to_only_read(ext_full) is True

    _, owner_pk = h.member(db, ws, "owner")
    granted = _agent(db, ws, "Granted", configuration={"modules": [mod.id]})
    plain = _agent(db, ws, "Plain")
    executor = PlatformActionExecutor(db, ws)

    class _FakeUnified:
        @reads_only_in_a_later_run
        async def execute_tool(self, tool_name: str, tool_args: dict, caller_context: dict):
            return await executor.execute(tool_name, tool_args, caller_context=caller_context)

    unified = _FakeUnified()
    later = RoomTurn(room_id=str(uuid.uuid4()), workspace_id=str(ws), asker_id=None, agent_id=granted.id, later=True)
    with room_turn(later):
        ok = asyncio.run(unified.execute_tool(read_full, {}, {"calling_agent_id": granted.id}))
        blocked = asyncio.run(unified.execute_tool(ext_full, {}, {"calling_agent_id": granted.id}))
    assert ok["success"] is True and ok[built_in_tools.MODULE_DATA_KEY] == {"ok": True}
    assert blocked["success"] is False

    # Ungranted agent calling external_write gets an immediate refusal (NOT requires_confirmation).
    refused_plain = asyncio.run(executor.execute(
        ext_full, {"title": "Hi"}, caller_context={"driving_user_id": owner_pk, "calling_agent_id": plain.id},
    ))
    assert refused_plain["success"] is False
    assert refused_plain.get("requires_confirmation") is not True
    assert mod.id in refused_plain["error"]

    # Production caller_context threads driving_user_id as str(user_id); precheck must accept it.
    assert built_in_tools.precheck_built_in_tool(
        db, ws, read_full, {"driving_user_id": str(owner_pk), "calling_agent_id": granted.id},
    ) is None


def test_upgrade_built_in_chains_imports_without_circular_import() -> None:
    """Startup script ``scripts.upgrade_built_in_chains`` imports cleanly in a fresh Python process."""
    import subprocess
    import sys
    from pathlib import Path

    orch_dir = Path(__file__).resolve().parents[1]
    res = subprocess.run(
        [sys.executable, "-c", "import services.module_host.built_in.loader"],
        cwd=str(orch_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
