"""Tests for issue #1807: agent usage averages, metrics writers, and sanitized room reply parts."""
from __future__ import annotations

import asyncio
import importlib.util
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch
from uuid import uuid4

ORCH = Path(__file__).resolve().parents[1]


def _load_module(name: str, rel_path: str):
    """Load a pure module by path so tests stay isolated from heavy package __init__ imports."""
    spec = importlib.util.spec_from_file_location(name, ORCH / rel_path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _usage_view():
    try:
        from services import agent_usage_view
        return agent_usage_view
    except Exception:  # noqa: BLE001 — lightweight local venv lacks optional deps pulled by services/__init__
        return _load_module("_test_agent_usage_view", "services/agent_usage_view.py")


def _rooms_views():
    try:
        from services.rooms import views
        return views
    except Exception:  # noqa: BLE001 — lightweight local venv lacks optional deps pulled by services/__init__
        rooms_mod = types.ModuleType("core.models.rooms")
        rooms_mod.MENTION_AGENT = "agent"
        rooms_mod.MENTION_USER = "user"
        ts_mod = types.ModuleType("core.utils.timestamps")
        ts_mod.utc_iso = lambda value: value.isoformat() if value else None
        roster_mod = types.ModuleType("services.rooms.roster")
        roster_mod.UNNAMED_AGENT = "Agent"
        roster_mod.UNNAMED_PERSON = "Someone"
        roster_mod.Roster = object
        roster_mod.RosterEntry = object
        stubs = {
            "core.models.rooms": rooms_mod,
            "core.utils.timestamps": ts_mod,
            "services.rooms.roster": roster_mod,
        }
        with patch.dict(sys.modules, stubs):
            return _load_module("_test_rooms_views", "services/rooms/views.py")


class TestPerformanceOfAverages:
    def test_falls_back_to_total_tokens_divided_by_total_tasks(self):
        performance_of = _usage_view().performance_of
        agent = NS(
            name="Scout",
            status="active",
            performance_metrics={"success_rate": 0.75, "total_tasks_executed": 4},
            model_usage_stats={"total_tokens": 1001, "total_cost": 0.25, "total_requests": 8},
        )
        answer = performance_of(1, agent, {})
        assert answer["average_tokens_per_task"] == 250
        assert answer["average_response_time"] == 0

    def test_prefers_stored_avg_tokens_and_converts_avg_ms_to_seconds(self):
        performance_of = _usage_view().performance_of
        agent = NS(
            name="Ada",
            status="active",
            performance_metrics={
                "success_rate": 1.0,
                "total_tasks_executed": 5,
                "avg_execution_time_ms": 2345,
                "avg_tokens_per_task": 612,
            },
            model_usage_stats={"total_tokens": 5000, "total_cost": 0.5, "total_requests": 5},
        )
        answer = performance_of(2, agent, {})
        assert answer["average_tokens_per_task"] == 612
        assert answer["average_response_time"] == 2.35

    def test_returns_zero_when_tasks_or_tokens_missing_or_non_positive(self):
        performance_of = _usage_view().performance_of
        no_tasks = NS(
            name="Idle",
            status="active",
            performance_metrics={"success_rate": 0, "total_tasks_executed": 0, "avg_execution_time_ms": -50},
            model_usage_stats={"total_tokens": 500},
        )
        answer = performance_of(3, no_tasks, {})
        assert answer["average_tokens_per_task"] == 0
        assert answer["average_response_time"] == 0

        zero_tokens = NS(
            name="Quiet",
            status="active",
            performance_metrics={"success_rate": 1.0, "total_tasks_executed": 3, "avg_tokens_per_task": 0},
            model_usage_stats={"total_tokens": 0},
        )
        assert performance_of(4, zero_tokens, {})["average_tokens_per_task"] == 0


class TestRecordTaskMetrics:
    def test_starts_fresh_execution_time_count_for_legacy_rows_without_avg_ms(self):
        record_task_metrics = _usage_view().record_task_metrics
        first = record_task_metrics(
            {"total_tasks_executed": 100, "success_count": 100},
            success=True,
            now_iso="2026-12-22T00:00:00+00:00",
            duration_ms=1200,
            tokens_used=300,
        )
        assert first["total_tasks_executed"] == 101
        assert first["avg_execution_time_ms"] == 1200.0
        assert first["execution_time_count"] == 1
        assert first["avg_tokens_per_task"] == 300

        second = record_task_metrics(
            first,
            success=False,
            now_iso="2026-12-22T00:01:00+00:00",
            duration_ms=1800,
            tokens_used=500,
        )
        assert second["total_tasks_executed"] == 102
        assert second["failure_count"] == 1
        assert second["avg_execution_time_ms"] == 1500.0
        assert second["execution_time_count"] == 2

    def test_continues_rolling_average_for_legacy_row_with_existing_avg_ms(self):
        record_task_metrics = _usage_view().record_task_metrics
        updated = record_task_metrics(
            {"total_tasks_executed": 10, "success_count": 10, "avg_execution_time_ms": 2000},
            success=True,
            now_iso="2026-12-22T00:00:00+00:00",
            duration_ms=3100,
            usage_stats={"total_tokens": 2200},
        )
        assert updated["avg_execution_time_ms"] == 2100.0
        assert updated["execution_time_count"] == 11
        assert updated["avg_tokens_per_task"] == 200

    def test_ignores_unmeasured_duration_and_tokens(self):
        record_task_metrics = _usage_view().record_task_metrics
        updated = record_task_metrics(
            {"total_tasks_executed": 2, "success_count": 2, "avg_execution_time_ms": 900, "execution_time_count": 2},
            success=True,
            now_iso="2026-12-22T00:00:00+00:00",
            duration_ms=0,
            tokens_used=0,
        )
        assert updated["avg_execution_time_ms"] == 900
        assert updated["execution_time_count"] == 2
        assert "avg_tokens_per_task" not in updated

    def test_tracks_token_sample_count_as_rolling_float(self):
        record_task_metrics = _usage_view().record_task_metrics
        first = record_task_metrics(
            {"total_tasks_executed": 5, "success_count": 5},
            success=True,
            now_iso="2026-12-22T00:00:00+00:00",
            tokens_used=100,
        )
        second = record_task_metrics(
            first,
            success=True,
            now_iso="2026-12-22T00:01:00+00:00",
            tokens_used=101,
        )
        assert first["token_sample_count"] == 1
        assert second["token_sample_count"] == 2
        assert second["avg_tokens_per_task"] == 100.5

    def test_sanitizes_invalid_numeric_and_mapping_inputs(self):
        usage_view = _usage_view()
        record_task_metrics = usage_view.record_task_metrics
        performance_of = usage_view.performance_of

        bad_values = (float("inf"), float("nan"), True, False, "bad", -10)
        for bad in bad_values:
            updated = record_task_metrics(
                {"total_tasks_executed": -3, "execution_time_count": -2, "success_count": bad, "failure_count": bad},
                success=True,
                now_iso="2026-12-22T00:00:00+00:00",
                duration_ms=bad,
                tokens_used=bad,
                usage_stats="not-a-mapping",
            )
            assert updated["total_tasks_executed"] == 1
            assert updated["success_count"] == 1
            assert updated["failure_count"] == 0
            assert "avg_execution_time_ms" not in updated
            assert "avg_tokens_per_task" not in updated

        non_mapping = record_task_metrics(
            "not-a-mapping",
            success=False,
            now_iso="2026-12-22T00:00:00+00:00",
            usage_stats=None,
        )
        assert non_mapping["total_tasks_executed"] == 1
        assert non_mapping["failure_count"] == 1

        bad_agent = NS(
            name="Bad",
            status="active",
            performance_metrics={"success_rate": "0.5", "total_tasks_executed": float("nan"), "avg_execution_time_ms": float("inf")},
            model_usage_stats="not-a-mapping",
        )
        answer = performance_of(9, bad_agent, {})
        assert answer["success_rate"] == 0
        assert answer["total_tasks"] == 0
        assert answer["average_response_time"] == 0
        assert answer["average_tokens_per_task"] == 0


class TestMetricsWriters:
    def test_recipe_executor_aggregates_duration_and_tokens_per_agent(self):
        from api.recipe_executor import _update_agent_performance_metrics

        agent_a = NS(id=1, performance_metrics=None, model_usage_stats=None)
        agent_b = NS(id=2, performance_metrics=None, model_usage_stats={"total_tokens": 400})
        db = MagicMock()
        db.query.return_value.filter.return_value.all.return_value = [agent_a, agent_b]

        step_results = [
            {"agent_id": "1", "duration_ms": 400, "tokens_used": 100},
            {"agent_id": 1, "duration_ms": 600, "tokens_used": 200},
            {"agent_id": 2, "duration_ms": 1500, "tokens_used": 50},
            {"agent_id": True, "duration_ms": 999, "tokens_used": 999},
            {"agent_id": "bad", "duration_ms": 999, "tokens_used": 999},
        ]
        with patch("sqlalchemy.orm.attributes.flag_modified") as flag_mod:
            _update_agent_performance_metrics(db, step_results, success=True)

        assert agent_a.performance_metrics["avg_execution_time_ms"] == 1000.0
        assert agent_a.performance_metrics["avg_tokens_per_task"] == 300
        assert agent_b.performance_metrics["avg_execution_time_ms"] == 1500.0
        assert agent_b.performance_metrics["avg_tokens_per_task"] == 400
        flag_mod.assert_any_call(agent_a, "performance_metrics")
        flag_mod.assert_any_call(agent_b, "performance_metrics")
        db.commit.assert_called_once()

    def test_chatbot_post_response_persists_duration_and_tokens(self):
        from consumers.chatbot.service import StreamingChatService

        agent_row = NS(id=7, performance_metrics=None, model_usage_stats=None)
        svc = StreamingChatService.__new__(StreamingChatService)
        svc.db = MagicMock()
        svc.db.query.return_value.filter.return_value.first.return_value = agent_row
        svc._turn_started = time.perf_counter() - 0.5
        svc.widget_mode = True  # skip memory write

        response = NS(usage={"prompt_tokens": 300, "completion_tokens": 120})

        async def _run():
            async for _ in svc._post_response("hi", "hello", "c1", NS(), 7, response):
                pass

        with patch("sqlalchemy.orm.attributes.flag_modified") as flag_mod:
            asyncio.run(_run())
        assert agent_row.performance_metrics["total_tasks_executed"] == 1
        assert agent_row.performance_metrics["avg_execution_time_ms"] >= 400
        assert agent_row.performance_metrics["avg_tokens_per_task"] == 420
        flag_mod.assert_called_once_with(agent_row, "performance_metrics")
        svc.db.commit.assert_called_once()


class TestReplyPartsSanitization:
    def test_message_parts_view_keeps_public_fields_and_strips_private_keys(self):
        message_parts_view = _rooms_views().message_parts_view
        parts = [
            {"type": "reasoning", "text": "Think first.", "secret": "drop-me"},
            {"type": "narration", "narration": "Checking board.", "internal_id": 99},
            {
                "type": "receipts",
                "extra": "drop-me",
                "receipts": [
                    {
                        "action": "tasks.update",
                        "kind": "write",
                        "status": "done",
                        "subject": "#12",
                        "effect": "moved to Done",
                        "link": "/command-center/board?task_id=12",
                        "reason": None,
                        "token": "leaked-secret",
                    },
                    {
                        "action": "docs.open",
                        "kind": "read",
                        "status": "done",
                        "subject": {"nested": "bad"},
                        "link": "https://evil.example/phish",
                    },
                    {
                        "action": "docs.open",
                        "kind": "read",
                        "status": "done",
                        "link": "//evil.example/phish",
                    },
                    "not-a-dict",
                ],
            },
            {"type": "text", "text": "**Done**.", "page_context": True},
            {"type": "internal_debug", "data": "hidden"},
            "bad-part",
            {"type": "removed", "by": "admin"},
            {"type": "picture", "url": "private"},
        ]

        sanitized = message_parts_view(parts)
        assert sanitized == [
            {"type": "reasoning", "reasoning": "Think first."},
            {"type": "narration", "narration": "Checking board."},
            {
                "type": "receipts",
                "receipts": [
                    {
                        "action": "tasks.update",
                        "kind": "write",
                        "status": "done",
                        "subject": "#12",
                        "effect": "moved to Done",
                        "link": "/command-center/board?task_id=12",
                        "reason": None,
                    },
                    {
                        "action": "docs.open",
                        "kind": "read",
                        "status": "done",
                        "link": None,
                    },
                    {
                        "action": "docs.open",
                        "kind": "read",
                        "status": "done",
                        "link": None,
                    },
                ],
            },
            {"type": "text", "text": "**Done**."},
            {"type": "removed"},
            {"type": "picture"},
        ]

    def test_row_view_includes_sanitized_parts(self):
        views_mod = _rooms_views()
        try:
            from services.rooms.reply_views import _row_view
        except Exception:  # noqa: BLE001 — lightweight local venv lacks optional deps pulled by services/__init__
            ts_mod = types.ModuleType("core.utils.timestamps")
            ts_mod.utc_iso = lambda value: value.isoformat() if value else None
            rooms_mod = types.ModuleType("core.models.rooms")
            rooms_mod.CHAT_KIND_ROOM = "room"
            history_mod = types.ModuleType("consumers.chatbot.model_history")
            history_mod.NO_ANSWER_SENTENCES = ()
            errors_mod = types.ModuleType("consumers.chatbot.turn_errors")
            errors_mod.TURN_ERROR_ORIGIN = "turn_error"
            ask_mod = types.ModuleType("services.rooms.ask_delivery")
            ask_mod.NOTE_ORIGIN = "ask_note"
            msg_mod = types.ModuleType("services.rooms.messages")
            msg_mod.AGENTS_ROLE = "assistant"
            stubs = {
                "core.utils.timestamps": ts_mod,
                "core.models.rooms": rooms_mod,
                "consumers.chatbot.model_history": history_mod,
                "consumers.chatbot.turn_errors": errors_mod,
                "services.rooms.ask_delivery": ask_mod,
                "services.rooms.messages": msg_mod,
                "services.rooms.views": views_mod,
            }
            with patch.dict(sys.modules, stubs):
                _row_view = _load_module("_test_rooms_reply_views", "services/rooms/reply_views.py")._row_view

        row = NS(
            id=uuid4(),
            chat_id=uuid4(),
            room_title="Launch",
            created_at=None,
            parts=[
                {"type": "reasoning", "text": "step 1", "private": "x"},
                {"type": "text", "text": "Final answer.", "secret": "y"},
            ],
        )
        view = _row_view(row)
        assert view["excerpt"] == "Final answer."
        assert view["parts"] == [
            {"type": "reasoning", "reasoning": "step 1"},
            {"type": "text", "text": "Final answer."},
        ]
