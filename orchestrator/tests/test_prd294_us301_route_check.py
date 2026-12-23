"""PRD-294 US-301: the check of each stored prompt's model, and what queues it (§4.6).

The comparison is pure; the check over prompts runs on faked reads (the queries themselves are proved on
Postgres in ``test_prd294_us302_retest_ticket_realdb.py``). Every trigger only queues: the queue is faked, and the
check itself is replaced by one that fails the test if it ever runs inside the write.
"""
from __future__ import annotations

import asyncio
import uuid
from datetime import datetime, timezone
from types import SimpleNamespace as NS

import pytest

from api import system_settings as settings_api
from core.llm import auto_model_sync as sync
from core.services import prompt_route_check as check
from services import prompt_route_jobs as jobs

PLANNER_GPT = check.route_key("planner", "openai", "gpt-5.5")
ADMIN = NS(auth_type="clerk", user=NS(system_role="admin"))


# ── the comparison ──────────────────────────────────────────────────────────

def test_the_same_route_is_not_a_change():
    assert not check.route_changed(check.route_key("planner", "openai", "gpt-5.5"), PLANNER_GPT)


def test_a_changed_model_is_a_change():
    assert check.route_changed(check.route_key("planner", "openai", "gpt-6"), PLANNER_GPT)


def test_a_changed_provider_is_a_change():
    assert check.route_changed(check.route_key("planner", "openrouter", "gpt-5.5"), PLANNER_GPT)


def test_with_no_run_yet_there_is_nothing_to_compare():
    assert not check.route_changed(PLANNER_GPT, None)


def test_an_empty_or_padded_part_reads_as_the_same_route():
    assert check.route_key("planner", "", " gpt-5.5 ") == check.route_key("planner", None, "gpt-5.5")


# ── the check over the stored prompts ───────────────────────────────────────

def _prompt(slug="task-decomposer"):
    return NS(id=uuid.uuid4(), slug=slug, display_name="Mission planning")


def _run(live_id, route=("planner", "openai", "gpt-5.5"), *, as_draft=True, draft_failed=1, live_failed=3):
    other = uuid.uuid4()
    return NS(id=uuid.uuid4(), draft_version_id=live_id if as_draft else other,
              live_version_id=other if as_draft else live_id, route_service=route[0], route_provider=route[1],
              route_model=route[2], draft_failed=draft_failed, live_failed=live_failed)


@pytest.fixture
def stored(monkeypatch):
    """``stored(prompts_runs, now)``: each prompt with its latest finished run on its live version (or None),
    and the route a run would take now."""
    def install(prompts_runs, now):
        pairs = [(prompt, NS(id=uuid.uuid4())) for prompt, _ in prompts_runs]
        runs = {pair[1].id: run_of(pair[1].id) for pair, (_, run_of) in zip(pairs, prompts_runs)}
        install.asked = []
        monkeypatch.setattr(check, "prompts_with_cases", lambda db: pairs)
        monkeypatch.setattr(check, "latest_finished_run", lambda db, prompt_id, live_id: runs[live_id])

        def now_route(db, slug, workspace_id):
            install.asked.append(slug)
            return now

        monkeypatch.setattr(check, "route_now", now_route)
        monkeypatch.setattr(check, "broke_lately", lambda db, prompt_id, live_id, route: install.broke)
        return pairs
    install.broke = False
    return install


def test_a_prompt_with_no_run_on_its_live_version_is_not_changed_and_its_route_is_not_read(stored):
    stored([(_prompt(), lambda live_id: None)], check.route_key("planner", "openai", "gpt-6"))
    assert check.route_changes(object(), "ws") == () and stored.asked == []


def test_a_prompt_on_the_same_route_is_not_changed(stored):
    stored([(_prompt(), _run)], PLANNER_GPT)
    assert check.route_changes(object(), "ws") == ()


def test_a_moved_route_is_a_change_naming_both_routes_and_the_old_failures(stored):
    new = check.route_key("planner", "anthropic", "claude-sonnet-5-5")
    pairs = stored([(_prompt(), lambda live_id: _run(live_id, draft_failed=1))], new)
    (change,) = check.route_changes(object(), "ws")
    assert (change.old, change.new, change.old_failed) == (PLANNER_GPT, new, 1)
    assert change.live_version_id == pairs[0][1].id and change.slug == "task-decomposer"


def test_a_moved_route_whose_re_test_broke_lately_is_not_a_change_yet(stored):
    stored.broke = True
    stored([(_prompt(), _run)], check.route_key("planner", "openai", "gpt-6"))
    assert check.route_changes(object(), "ws") == ()


def test_the_old_failures_are_the_live_arms_when_the_live_version_was_the_one_compared(stored):
    stored([(_prompt(), lambda live_id: _run(live_id, as_draft=False, live_failed=3))],
           check.route_key("planner", "openai", "gpt-6"))
    assert check.route_changes(object(), "ws")[0].old_failed == 3


def test_a_model_that_cannot_run_now_is_skipped(stored):
    stored([(_prompt(), _run)], None)
    assert check.route_changes(object(), "ws") == ()


def test_a_prompt_whose_route_cannot_be_read_never_hides_the_others(stored, monkeypatch):
    new = check.route_key("planner", "openai", "gpt-6")
    stored([(_prompt("task-decomposer"), _run), (_prompt("mission-replanner"), _run)], new)

    def now_route(db, slug, workspace_id):
        if slug == "task-decomposer":
            raise RuntimeError("settings unreadable")
        return new

    monkeypatch.setattr(check, "route_now", now_route)
    assert [change.slug for change in check.route_changes(object(), "ws")] == ["mission-replanner"]


# ── the triggers queue, and never run the check ─────────────────────────────

@pytest.fixture
def queue(monkeypatch):
    """Records what is queued; the check itself fails the test if a write runs it."""
    queued = []
    monkeypatch.setattr(jobs, "enqueue_now", lambda kind, payload, **options: queued.append((kind, payload, options)))

    def ran_inline(*args, **kwargs):
        raise AssertionError("the check ran inside the write")

    monkeypatch.setattr(jobs, "run_check", ran_inline)
    monkeypatch.setattr(check, "route_changes", ran_inline)
    monkeypatch.setattr(settings_api, "_enforce_setting_policy", lambda *args: None)
    return queued


class _SettingsDb:
    def __init__(self, setting):
        self.setting, self.committed = setting, 0

    def query(self, *entities):
        return self

    def filter(self, *criteria):
        return self

    def first(self):
        return self.setting

    def all(self):
        return [self.setting]

    def commit(self):
        self.committed += 1

    def rollback(self):
        pass

    def flush(self):
        pass

    def refresh(self, obj):
        pass


def _setting(category, key, value, default=None):
    return NS(id=7, category=category, key=key, value=value, default_value=default, description=None,
              is_sensitive=False, is_required=False, updated_at=None, set_at=None, set_by=None)


@pytest.fixture
def writes(monkeypatch):
    """The parts of a settings save that reach the database or the register's checks, stood in: the tests below
    prove only what a write queues. The save itself, and what it counts as a change, run as they are."""
    monkeypatch.setattr(settings_api, "_refuse_write", lambda *args: None)
    monkeypatch.setattr(settings_api, "resolve_user_pk", lambda db, ctx: None)
    monkeypatch.setattr(settings_api, "_views", lambda db, settings: [])
    monkeypatch.setattr(settings_api, "_commit_reset", lambda db, ctx, changed: db.commit())


def _save(setting, value):
    """One row saved through the bulk save, the one way a setting is changed; the fake session and the answer."""
    db = _SettingsDb(setting)
    answer = settings_api.bulk_update_settings(
        request=None, updates=[settings_api.BulkUpdateItem(id=setting.id, value=value)], db=db, ctx=ADMIN)
    return db, answer


def _checks(queued):
    return [(kind, payload["trigger"]) for kind, payload, _ in queued]


@pytest.mark.parametrize("category, key", sorted(jobs.ROUTE_SETTINGS))
def test_a_save_that_moves_a_prompts_model_queues_one_check_for_later(queue, writes, category, key):
    before = datetime.now(timezone.utc)
    _save(_setting(category, key, "old"), "new")
    assert _checks(queue) == [(jobs.CHECK_KIND, jobs.TRIGGER_SETTINGS)]
    assert queue[0][2]["run_at"] > before


@pytest.mark.parametrize("category, key, old, new", [
    ("system_llm", "model", "claude-haiku-5-5", "claude-haiku-5-5"),   # unchanged
    ("system_llm", "temperature", "0.7", "0.2"),                       # not a model
    ("memory", "retention_days", "30", "60"),                          # not a model
])
def test_a_save_that_moves_no_prompts_model_queues_nothing(queue, writes, category, key, old, new):
    _save(_setting(category, key, old), new)
    assert queue == []


def test_a_save_and_a_reset_each_queue_one_check(queue, writes):
    _save(_setting("system_llm", "model", "gpt-5.5"), "gpt-6")
    settings_api.reset_settings_to_defaults(
        category="coordination", key=None,
        db=_SettingsDb(_setting("coordination", "verifier_fallback_model", "a", "b")), ctx=ADMIN)
    assert _checks(queue) == [(jobs.CHECK_KIND, jobs.TRIGGER_SETTINGS)] * 2


def test_a_check_that_cannot_be_queued_is_logged_and_the_write_still_succeeds(monkeypatch, queue, writes, caplog):
    def broken(*args, **kwargs):
        raise RuntimeError("queue unavailable")

    monkeypatch.setattr(jobs, "enqueue_now", broken)
    setting = _setting("system_llm", "model", "gpt-5.5")
    db, answer = _save(setting, "gpt-6")
    assert answer["message"] == "Updated 1 settings successfully"
    assert setting.value == "gpt-6" and db.committed == 1
    assert "could not be queued" in caplog.text


def test_the_auto_model_restamp_queues_a_check_after_the_rows_moved(queue, monkeypatch):
    monkeypatch.setattr(sync, "restamp_inheriting_auto_agents", lambda db: {"moved": 1})
    sync.restamp_after_settings_change(_SettingsDb(None), [], [])
    assert _checks(queue) == [(jobs.CHECK_KIND, jobs.TRIGGER_RESTAMP)]


def test_a_failed_restamp_queues_nothing(queue, monkeypatch):
    def boom(db):
        raise RuntimeError("pool gone")

    monkeypatch.setattr(sync, "restamp_inheriting_auto_agents", boom)
    with pytest.raises(sync.AutoRestampError):
        sync.restamp_after_settings_change(_SettingsDb(None), [], [])
    assert queue == []


def test_the_platform_tool_queues_a_check_too(queue, monkeypatch):
    from core.llm import model_policy_install
    from core.settings_register import resolver
    from modules.tools.discovery import handlers_workspace as tools

    monkeypatch.setattr(model_policy_install, "check_system_setting_write", lambda *args: (True, None))
    monkeypatch.setattr(resolver, "write_refusal", lambda *args: None)  # the register's check is not under test
    setting = _setting("memory", "distill_model", "gpt-5.5")
    out = asyncio.run(tools.update_system_setting(_SettingsDb(setting), uuid.uuid4(), {
        "category": "memory", "key": "distill_model", "value": "gpt-6"}))
    assert out["success"] is True and _checks(queue) == [(jobs.CHECK_KIND, jobs.TRIGGER_SETTINGS)]


# ── the daily and boot checks ───────────────────────────────────────────────

def test_the_scheduler_declares_the_daily_check_and_queues_one_at_boot(monkeypatch):
    from core.jobs import schedules

    declared, queued = [], []
    monkeypatch.setattr(schedules, "schedule",
                        lambda scheduler, kind, sid, trigger, **options: declared.append((kind, sid, trigger, options)))
    monkeypatch.setattr(jobs, "queue_check", lambda trigger, **options: queued.append((trigger, options)))
    asyncio.run(jobs.PromptRouteScheduler().start(object()))
    (kind, sid, trigger, options), = declared
    assert (kind, sid, options["payload"]) == (jobs.CHECK_KIND, schedules.PLATFORM, {"trigger": jobs.TRIGGER_DAILY})
    assert str(trigger.fields[trigger.FIELD_NAMES.index("hour")]) == str(jobs.DAILY_CHECK_HOUR_UTC)
    assert queued == [(jobs.TRIGGER_BOOT, {"delay_seconds": jobs.BOOT_DELAY_SECONDS})]


def test_every_worker_can_run_the_checks_and_the_leader_starts_the_scheduler():
    from core.jobs import worker
    from core.jobs.registry import kind_of
    from services import scheduler_boot

    assert "services.prompt_route_jobs" in worker.HANDLER_MODULES
    assert (None, "PromptRouteScheduler", "services.prompt_route_jobs",
            "get_prompt_route_scheduler") in scheduler_boot._BEFORE_SCHEDULED_TASKS
    assert kind_of(jobs.CHECK_KIND).concurrency == 1 and kind_of(jobs.VERDICT_KIND).concurrency == 1


def test_a_check_with_no_default_workspace_starts_nothing(monkeypatch):
    from core.auth import session_audit

    monkeypatch.setattr(session_audit, "audit_workspace", lambda workspace_id=None: None)
    monkeypatch.setattr(check, "route_changes", lambda db, ws: pytest.fail("read with no workspace"))
    assert jobs.run_check(object(), jobs.TRIGGER_DAILY) == {"changed": 0, "started": 0}
