"""One piece of work reads the system settings in one query (``core.llm.settings_snapshot``).

Every lenient settings read was a database session of its own: about seven for one model manager,
and several managers for "where model calls go". Pinned here:

* inside ``settings_snapshot()`` any number of reads is one session, and building a manager is one;
* with no snapshot, or once it has closed, every read asks the database, so a saved setting counts
  on the next request; inside one it counts after ``forget()``;
* the strict read never asks the snapshot;
* a load that failed is asked for again, unless the block has one try, and the block says it failed;
* a block inside another shares its snapshot.

The table is a real one, in memory.
"""
from __future__ import annotations

import contextvars

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import core.database.database as database
from core.llm import call_map, settings_snapshot as snapshots
from core.llm import manager as llm_manager
from core.llm.settings_snapshot import settings_snapshot
from core.models.system_settings import SystemSetting

ROWS = {
    ("system_llm", "provider"): "openrouter", ("system_llm", "model"): "vendor/small",
    ("system_llm", "temperature"): "0.1", ("system_llm", "max_tokens"): "900",
    ("orchestrator_llm", "provider"): "openrouter", ("orchestrator_llm", "model"): "vendor/large",
    ("chatbot", "max_tool_iterations"): "12",
}
CURSOR = ("field_compaction", "cursor:one-workspace")  # a category the settings register does not hold


class _Table:
    """The settings table behind ``SessionLocal``; counts the sessions it hands out."""

    def __init__(self) -> None:
        engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        SystemSetting.__table__.create(bind=engine)
        self._sessions = sessionmaker(bind=engine)
        self.opened = 0
        self.down = False

    def __call__(self):
        self.opened += 1
        if self.down:
            raise RuntimeError("the database is away")
        return self._sessions()

    def save(self, category: str, key: str, value: str) -> None:
        db = self._sessions()
        row = db.query(SystemSetting).filter_by(category=category, key=key).first()
        if row is None:
            db.add(SystemSetting(category=category, key=key, value=value))
        else:
            row.value = value
        db.commit()
        db.close()


@pytest.fixture
def table(monkeypatch):
    table = _Table()
    for (category, key), value in {**ROWS, CURSOR: "page-7"}.items():
        table.save(category, key, value)
    monkeypatch.setattr(database, "SessionLocal", table)
    return table


@pytest.fixture
def keyed(monkeypatch):
    """Every provider has a key, found without the database, and no install lock is on."""
    monkeypatch.setattr(llm_manager.config, "ENTERPRISE_LLM_PROVIDER", "")
    monkeypatch.setattr(llm_manager, "settings_credential_fields",
                        lambda *_a, **_k: llm_manager._CredentialFields(api_key="example"))
    monkeypatch.setattr(llm_manager.output_budget, "manager_budgets", lambda *_a, **_k: (None, None))


def _read(category: str = "chatbot", key: str = "max_tool_iterations", default=None):
    return llm_manager.get_system_setting(category, key, default)


def test_without_a_snapshot_each_read_is_a_session(table):
    assert [_read(), _read()] == ["12", "12"]
    assert table.opened == 2


def test_inside_a_snapshot_every_read_is_one_session(table):
    with settings_snapshot():
        found = {place: _read(*place) for place in ROWS}
        missing = _read("chatbot", "no_such_key", "fallback")

    assert found == ROWS and missing == "fallback"
    assert table.opened == 1


def test_a_snapshot_nobody_reads_opens_no_session(table):
    with settings_snapshot():
        pass

    assert table.opened == 0


def test_a_saved_setting_counts_in_the_next_snapshot(table):
    with settings_snapshot():
        assert _read() == "12"
    table.save("chatbot", "max_tool_iterations", "3")
    with settings_snapshot():
        assert _read() == "3"


def test_a_setting_saved_inside_the_block_is_read_after_forget(table):
    with settings_snapshot():
        assert _read() == "12"
        table.save("chatbot", "max_tool_iterations", "3")
        snapshots.forget()
        assert _read() == "3"


def test_the_strict_read_always_asks_the_database(table):
    with settings_snapshot():
        assert _read() == "12"
        table.save("chatbot", "max_tool_iterations", "3")
        assert llm_manager.read_system_setting("chatbot", "max_tool_iterations") == "3"


def test_a_block_inside_another_shares_its_snapshot(table):
    with settings_snapshot() as outer:
        _read()
        with settings_snapshot() as inner:
            _read("system_llm", "model")
        assert inner is outer and not outer.closed
        _read("system_llm", "provider")

    assert table.opened == 1


def test_work_that_outlives_the_block_reads_the_database(table):
    with settings_snapshot():
        _read()
        left_behind = contextvars.copy_context()
    table.save("chatbot", "max_tool_iterations", "3")

    assert left_behind.run(_read) == "3"


def test_a_failed_load_gives_the_default_and_is_not_kept(table):
    table.down = True
    with settings_snapshot() as snapshot:
        assert _read(default="fallback") == "fallback" and snapshot.failed
        table.down = False
        assert _read(default="fallback") == "12"
        assert snapshot.failed, "what the block read is part default, part stored"


def test_a_block_with_one_try_asks_a_database_that_failed_once(table):
    with settings_snapshot() as outer:
        _read()
        table.down = True
        with settings_snapshot(one_try=True) as snapshot:
            assert _read(default="fallback") == "fallback"
            table.down = False
            assert _read(default="fallback") == "fallback" and snapshot.failed
        assert snapshot is not outer and not outer.failed
        assert _read(default="fallback") == "12"

    assert table.opened == 2


def test_a_row_outside_the_register_is_read_on_its_own(table):
    with settings_snapshot():
        _read()
        assert _read(*CURSOR) == "page-7"

    assert table.opened == 2


def test_an_answer_is_asked_for_once_and_none_is_asked_for_again():
    asked = []

    def ask(name, answer):
        return snapshots.once(name, lambda: asked.append(name) or answer)

    with settings_snapshot():
        assert [ask("key", "found"), ask("key", "found")] == ["found", "found"]
        assert [ask("none", None), ask("none", None)] == [None, None]
    ask("key", "found")

    assert asked == ["key", "none", "none", "key"]


def test_building_a_manager_from_settings_is_one_settings_query(table, keyed):
    built = llm_manager.create_llm_manager(service_name="planner", workspace_id="ws-1").config

    assert (built.provider.value, built.model) == ("openrouter", "vendor/small")
    assert (built.temperature, built.max_tokens) == (0.1, 900)
    assert table.opened == 1


def test_a_provider_given_alone_still_takes_the_tiers_model(table, keyed):
    built = llm_manager.LLMManager(service_name="planner", provider="OpenRouter").config

    assert (built.provider.value, built.model) == ("openrouter", "vendor/small")


def test_where_calls_go_reads_the_settings_once(table, keyed, monkeypatch):
    tiers = tuple(caller for caller in call_map.CALLERS if caller.key in {"orchestrator", "system"})
    monkeypatch.setattr(call_map, "CALLERS", tiers)

    answer = call_map.where_calls_go()

    assert [entry["model"] for entry in answer["callers"]] == ["vendor/large", "vendor/small"]
    assert table.opened == 1
