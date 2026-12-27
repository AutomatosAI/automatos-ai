"""Regression tests for live k3s proving bugfixes (Issues #2194-#2199)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from sqlalchemy.engine import make_url

from core.database.tls import normalize_sync_database_url
from core.llm.clients.base import EmbeddingConfig
from core.llm.clients.openrouter_embedding import OpenRouterEmbeddingProvider
from core.llm.model_policy_install import DisallowedModelError
from core.security.server_key_excluded import EXCLUDED as SERVER_KEY_EXCLUDED_ACTIONS
from modules.tools.discovery.action_registry import ActionRegistry
from modules.tools.discovery.actions_monitoring import register_monitoring_actions
from services.coordinator_service import _POWER_MODE_DEFAULTS
from services.pdlc.app_check import AppCheckRunningError, _command_to_argv, execute_app_check
from services.pdlc.baseline_collector import (
    _MAX_COLLECTOR_WAIT_SECONDS,
    _persist_collected_baseline,
    _persist_with_retry,
    _poll_once,
    collect_baseline_in_background,
    schedule_baseline_collection,
)
from services.pdlc.workflow_sandbox import (
    SANDBOX_STEP_MIN_TIMEOUT_SECONDS,
    SANDBOX_STEP_MIN_TOOL_ITERATIONS,
    apply_workflow_sandbox_caps,
)
from services.sandbox.protocol import SandboxError
from services.workflow_engine.start import CannotStart, _agents


# ---------------------------------------------------------------------------
# Issue #2194: Sandbox workflow step iteration & timeout floor
# ---------------------------------------------------------------------------


def test_sandbox_step_floor_constants_exceed_standard_mode():
    standard = _POWER_MODE_DEFAULTS["standard"]
    assert standard["max_tool_iterations"] == 10
    assert SANDBOX_STEP_MIN_TOOL_ITERATIONS >= 30
    assert SANDBOX_STEP_MIN_TIMEOUT_SECONDS >= 420


def test_sandbox_step_receives_iteration_and_timeout_floor():
    """Sandbox workflow steps get >= 30 tool iterations and >= 420s timeout; normal steps keep defaults."""
    standard = dict(_POWER_MODE_DEFAULTS["standard"])
    max_mode = dict(_POWER_MODE_DEFAULTS["max"])
    none_caps = {"max_tool_iterations": None, "timeout_seconds": None}

    with_sandbox = apply_workflow_sandbox_caps(standard, {"session_id": "sbx-1"})
    without_sandbox = apply_workflow_sandbox_caps(standard, None)
    empty_sandbox = apply_workflow_sandbox_caps(standard, {})
    max_with_sandbox = apply_workflow_sandbox_caps(max_mode, {"session_id": "sbx-1"})
    none_with_sandbox = apply_workflow_sandbox_caps(none_caps, {"session_id": "sbx-1"})

    assert with_sandbox["max_tool_iterations"] >= SANDBOX_STEP_MIN_TOOL_ITERATIONS
    assert with_sandbox["timeout_seconds"] >= SANDBOX_STEP_MIN_TIMEOUT_SECONDS
    assert without_sandbox["max_tool_iterations"] == 10
    assert without_sandbox["timeout_seconds"] == 240
    assert empty_sandbox["max_tool_iterations"] == 10
    assert max_with_sandbox["timeout_seconds"] == max(max_mode["timeout_seconds"], SANDBOX_STEP_MIN_TIMEOUT_SECONDS)
    assert none_with_sandbox["max_tool_iterations"] == SANDBOX_STEP_MIN_TOOL_ITERATIONS
    assert none_with_sandbox["timeout_seconds"] == SANDBOX_STEP_MIN_TIMEOUT_SECONDS
    with patch("config.Config.COORDINATOR_TASK_EXECUTION_TIMEOUT", 600):
        global_override = apply_workflow_sandbox_caps(none_caps, {"session_id": "sbx-1"})
    assert global_override["timeout_seconds"] == 600


# ---------------------------------------------------------------------------
# Issue #2195: OpenRouter embedding HTTP 404 automatic fallback
# ---------------------------------------------------------------------------


class _FakeStatusError(Exception):
    def __init__(self, status_code: int, message: str = "error"):
        super().__init__(message)
        self.status_code = status_code


def _fake_embedding_response(dim: int, count: int = 1):
    return SimpleNamespace(
        data=[SimpleNamespace(index=i, embedding=[0.1] * dim) for i in range(count)],
        usage=SimpleNamespace(prompt_tokens=10, total_tokens=10),
    )


@pytest.mark.asyncio
async def test_openrouter_embedding_falls_back_on_404_and_caches_active_model():
    cfg = EmbeddingConfig(provider="openrouter", model="qwen/qwen3-embedding-8b", dimension=2048, api_key="sk-or-test")
    with patch("core.llm.model_policy_install.enforce_install_embedding_model", return_value=None):
        provider = OpenRouterEmbeddingProvider(cfg)

    calls: list[str] = []

    async def _create(*, model: str, **kwargs):
        calls.append(model)
        if model == "qwen/qwen3-embedding-8b":
            raise _FakeStatusError(404, "No endpoints found for qwen/qwen3-embedding-8b")
        return _fake_embedding_response(2560, count=len(kwargs["input"]) if isinstance(kwargs["input"], list) else 1)

    fake_client = SimpleNamespace(embeddings=SimpleNamespace(create=_create))
    with (
        patch.object(provider, "_client_for_loop", return_value=fake_client),
        patch("core.llm.model_policy_install.enforce_install_embedding_model", return_value=None),
        patch("core.llm.clients.openrouter_embedding.record_embedding_usage"),
    ):
        vec1 = await provider.generate_embedding("hello world")
        batch = await provider.generate_embeddings_batch(["a", "b"])

    assert len(vec1) == 2048
    assert len(batch) == 2 and all(len(v) == 2048 for v in batch)
    assert calls == ["qwen/qwen3-embedding-8b", "qwen/qwen3-embedding-4b", "qwen/qwen3-embedding-4b"]
    assert provider._active_model == "qwen/qwen3-embedding-4b"


@pytest.mark.asyncio
async def test_openrouter_embedding_batch_404_chains_and_truncates_to_candidate_ctx():
    cfg = EmbeddingConfig(provider="openrouter", model="qwen/qwen3-embedding-8b", dimension=2048, api_key="sk-or-test")
    with patch("core.llm.model_policy_install.enforce_install_embedding_model", return_value=None):
        provider = OpenRouterEmbeddingProvider(cfg)

    seen_lengths: dict[str, int] = {}

    async def _create(*, model: str, input, **_kwargs):
        seen_lengths[model] = len(input[0]) if isinstance(input, list) else len(input)
        if model in ("qwen/qwen3-embedding-8b", "qwen/qwen3-embedding-4b"):
            raise _FakeStatusError(404, "not found")
        return _fake_embedding_response(3072, count=len(input) if isinstance(input, list) else 1)

    fake_client = SimpleNamespace(embeddings=SimpleNamespace(create=_create))
    huge_text = "x" * 100_000
    with (
        patch.object(provider, "_client_for_loop", return_value=fake_client),
        patch("core.llm.model_policy_install.enforce_install_embedding_model", return_value=None),
        patch("core.llm.clients.openrouter_embedding.record_embedding_usage") as mock_usage,
    ):
        vecs = await provider.generate_embeddings_batch([huge_text, "short"])

    assert len(vecs) == 2 and len(vecs[0]) == 2048
    assert provider._active_model == "openai/text-embedding-3-large"
    assert provider.config.model == "openai/text-embedding-3-large"
    assert seen_lengths["openai/text-embedding-3-large"] == 8192 * 4
    # Usage records the truncated request texts, not the oversized raw text.
    recorded_texts = mock_usage.call_args.args[3]
    assert len(recorded_texts[0]) == 8192 * 4


@pytest.mark.asyncio
async def test_openrouter_embedding_skips_too_small_fallbacks_and_reraises_when_all_404():
    cfg = EmbeddingConfig(provider="openrouter", model="qwen/qwen3-embedding-8b", dimension=4096, api_key="sk-or-test")
    with patch("core.llm.model_policy_install.enforce_install_embedding_model", return_value=None):
        provider = OpenRouterEmbeddingProvider(cfg)

    calls: list[str] = []

    async def _create(*, model: str, **_kwargs):
        calls.append(model)
        raise _FakeStatusError(404, "not found")

    fake_client = SimpleNamespace(embeddings=SimpleNamespace(create=_create))
    with (
        patch.object(provider, "_client_for_loop", return_value=fake_client),
        patch("core.llm.model_policy_install.enforce_install_embedding_model", return_value=None),
    ):
        with pytest.raises(_FakeStatusError):
            await provider.generate_embedding("hello")

    # Neither 2560-dim nor 3072-dim fallback qualifies for a 4096-dim index.
    assert calls == ["qwen/qwen3-embedding-8b"]


@pytest.mark.asyncio
async def test_openrouter_embedding_does_not_fallback_on_non_404_errors():
    cfg = EmbeddingConfig(provider="openrouter", model="qwen/qwen3-embedding-8b", dimension=2048, api_key="sk-or-test")
    with patch("core.llm.model_policy_install.enforce_install_embedding_model", return_value=None):
        provider = OpenRouterEmbeddingProvider(cfg)

    calls: list[str] = []

    async def _create(*, model: str, **_kwargs):
        calls.append(model)
        raise _FakeStatusError(401, "Invalid API key")

    fake_client = SimpleNamespace(embeddings=SimpleNamespace(create=_create))
    with (
        patch.object(provider, "_client_for_loop", return_value=fake_client),
        patch("core.llm.model_policy_install.enforce_install_embedding_model", return_value=None),
    ):
        with pytest.raises(_FakeStatusError):
            await provider.generate_embedding("hello")

    assert calls == ["qwen/qwen3-embedding-8b"]


@pytest.mark.asyncio
async def test_openrouter_embedding_respects_install_policy_on_fallbacks():
    cfg = EmbeddingConfig(provider="openrouter", model="qwen/qwen3-embedding-8b", dimension=2048, api_key="sk-or-test")
    with patch("core.llm.model_policy_install.enforce_install_embedding_model", return_value=None):
        provider = OpenRouterEmbeddingProvider(cfg)

    def _policy(_provider: str, model_id: str):
        if model_id == "qwen/qwen3-embedding-4b":
            raise DisallowedModelError("blocked by install policy")

    calls: list[str] = []

    async def _create(*, model: str, **_kwargs):
        calls.append(model)
        if model == "qwen/qwen3-embedding-8b":
            raise _FakeStatusError(404, "not found")
        return _fake_embedding_response(3072, count=1)

    fake_client = SimpleNamespace(embeddings=SimpleNamespace(create=_create))
    with (
        patch.object(provider, "_client_for_loop", return_value=fake_client),
        patch("core.llm.model_policy_install.enforce_install_embedding_model", side_effect=_policy),
        patch("core.llm.clients.openrouter_embedding.record_embedding_usage"),
    ):
        await provider.generate_embedding("hello")

    assert calls == ["qwen/qwen3-embedding-8b", "openai/text-embedding-3-large"]


# ---------------------------------------------------------------------------
# Issue #2196: Compound shell check_command + background baseline collector
# ---------------------------------------------------------------------------


def test_command_to_argv_keeps_simple_commands_direct_and_wraps_compound_shell():
    assert _command_to_argv("pytest -q --junitxml=report.xml") == ("pytest", "-q", "--junitxml=report.xml")
    assert _command_to_argv('pytest -k "foo;bar"') == ("pytest", "-k", "foo;bar")
    assert _command_to_argv("ruff check . && pytest -q") == ("sh", "-c", "ruff check . && pytest -q")
    assert _command_to_argv("ruff check .&&pytest -q") == ("sh", "-c", "ruff check .&&pytest -q")
    assert _command_to_argv("ruff check .&&(pytest -q)") == ("sh", "-c", "ruff check .&&(pytest -q)")
    assert _command_to_argv("PYTHONPATH=. pytest -q") == ("sh", "-c", "PYTHONPATH=. pytest -q")
    assert _command_to_argv("pytest -q || echo failed") == ("sh", "-c", "pytest -q || echo failed")
    assert _command_to_argv("npm ci; npm test") == ("sh", "-c", "npm ci; npm test")
    assert _command_to_argv("pytest -q | tee out.log") == ("sh", "-c", "pytest -q | tee out.log")
    assert _command_to_argv("pytest -q > out.log") == ("sh", "-c", "pytest -q > out.log")
    assert _command_to_argv("pytest -q 2>&1") == ("sh", "-c", "pytest -q 2>&1")
    with pytest.raises(SandboxError):
        _command_to_argv("   ")
    with pytest.raises(SandboxError):
        _command_to_argv("echo $(whoami)")


@pytest.mark.asyncio
async def test_execute_app_check_poll_only_never_provisions_new_sandbox():
    fake_db = MagicMock()
    app_row = SimpleNamespace(id=uuid4(), allow_forks=False, check_command="pytest -q")
    with (
        patch("services.pdlc.app_check.find_pdlc_app", return_value=app_row),
        patch("services.pdlc.app_check._find_active_check_session", return_value=None),
        patch("services.pdlc.app_check._provision_and_start", new_callable=AsyncMock) as mock_prov,
    ):
        res = await execute_app_check(
            fake_db,
            workspace_id=uuid4(),
            run_id=uuid4(),
            app_ref=str(app_row.id),
            commit="a" * 40,
            poll_only=True,
        )
    assert res is None
    mock_prov.assert_not_awaited()


@pytest.mark.asyncio
async def test_baseline_collector_skips_when_session_already_collected():
    with (
        patch("services.pdlc.baseline_collector._has_active_baseline_session", return_value=False),
        patch("services.pdlc.baseline_collector.execute_app_check", new_callable=AsyncMock) as mock_exec,
    ):
        done = await _poll_once(
            workspace_id=uuid4(),
            app_id=uuid4(),
            run_id=uuid4(),
            commit="a" * 40,
            actor_id=1,
            owner_kind="app_baseline",
        )

    assert done is True
    mock_exec.assert_not_awaited()


@pytest.mark.asyncio
async def test_baseline_collector_polls_until_completion():
    with (
        patch("services.pdlc.baseline_collector._INITIAL_POLL_DELAY_SECONDS", 0.001),
        patch("services.pdlc.baseline_collector._poll_once", new_callable=AsyncMock, side_effect=[False, True]) as mock_poll,
    ):
        await collect_baseline_in_background(
            workspace_id=uuid4(),
            app_id=uuid4(),
            run_id=uuid4(),
            commit="b" * 40,
            actor_id=7,
            owner_kind="app_baseline",
            max_wait_seconds=10.0,
        )

    assert mock_poll.await_count == 2


@pytest.mark.asyncio
async def test_baseline_collector_poll_once_records_and_handles_running():
    fake_db = MagicMock()
    check_result = {"outcome": "passed", "passed": True, "counted": True, "tests_run": 5, "commit": "c" * 40}

    with (
        patch("services.pdlc.baseline_collector._has_active_baseline_session", return_value=True),
        patch("services.pdlc.baseline_collector.SessionLocal", return_value=fake_db),
        patch("services.pdlc.baseline_collector.execute_app_check", new_callable=AsyncMock, return_value=check_result),
        patch("services.pdlc.baseline_collector._persist_collected_baseline") as mock_persist,
    ):
        done = await _poll_once(
            workspace_id=uuid4(),
            app_id=uuid4(),
            run_id=uuid4(),
            commit="c" * 40,
            actor_id=3,
            owner_kind="app_baseline",
        )

    assert done is True
    mock_persist.assert_called_once()
    fake_db.close.assert_called_once()

    fake_db_running = MagicMock()
    with (
        patch("services.pdlc.baseline_collector._has_active_baseline_session", return_value=True),
        patch("services.pdlc.baseline_collector.SessionLocal", return_value=fake_db_running),
        patch(
            "services.pdlc.baseline_collector.execute_app_check",
            new_callable=AsyncMock,
            side_effect=AppCheckRunningError("still running"),
        ),
    ):
        done_running = await _poll_once(
            workspace_id=uuid4(),
            app_id=uuid4(),
            run_id=uuid4(),
            commit="d" * 40,
            actor_id=3,
            owner_kind="app_baseline",
        )

    assert done_running is False
    fake_db_running.rollback.assert_called_once()
    fake_db_running.close.assert_called_once()


def test_persist_collected_baseline_deduplicates_by_run_id():
    run_id = uuid4()
    app_row = SimpleNamespace(id=uuid4(), name="demo", level="checkable", main_baseline={"run_id": str(run_id)})
    fake_db = MagicMock()
    fake_db.query.return_value.filter.return_value.with_for_update.return_value.first.return_value = app_row

    with (
        patch("services.pdlc.baseline_collector.SessionLocal", return_value=fake_db),
        patch("services.pdlc.baseline_collector.record_baseline_and_audit") as mock_record,
    ):
        _persist_collected_baseline(uuid4(), app_row.id, run_id, "e" * 40, {"outcome": "could not check"}, 1)

    mock_record.assert_not_called()
    fake_db.rollback.assert_called_once()
    fake_db.close.assert_called_once()


@pytest.mark.asyncio
async def test_baseline_collector_max_wait_dedup_and_persist_retry():
    from core.models.pdlc_apps import MAX_TIMEOUT_SECONDS

    assert _MAX_COLLECTOR_WAIT_SECONDS >= float(MAX_TIMEOUT_SECONDS + 60)

    # Deduplication by run_id: scheduling twice returns the exact same task.
    run_id = uuid4()

    async def _noop(**_kwargs):
        return None

    with patch("services.pdlc.baseline_collector.collect_baseline_in_background", side_effect=_noop):
        t1 = schedule_baseline_collection(
            workspace_id=uuid4(), app_id=uuid4(), run_id=run_id,
            commit="f" * 40, actor_id=1, owner_kind="app_baseline",
        )
        t2 = schedule_baseline_collection(
            workspace_id=uuid4(), app_id=uuid4(), run_id=run_id,
            commit="f" * 40, actor_id=1, owner_kind="app_baseline",
        )
        assert t1 is t2
        await t1

    # Bounded persistence retry recovers from transient DB failure using retained result.
    attempts = {"n": 0}

    def _flaky_persist(*_args):
        attempts["n"] += 1
        if attempts["n"] < 2:
            raise RuntimeError("transient db blip")

    with (
        patch("services.pdlc.baseline_collector._PERSIST_RETRY_DELAYS", (0.001, 0.001)),
        patch("services.pdlc.baseline_collector._persist_collected_baseline", side_effect=_flaky_persist),
    ):
        ok = await _persist_with_retry(uuid4(), uuid4(), uuid4(), "f" * 40, {"outcome": "passed"}, 1)
    assert ok is True and attempts["n"] == 2


# ---------------------------------------------------------------------------
# Issue #2197: Sync engine normalizes asyncpg DATABASE_URL
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw_url", "expected"),
    [
        ("postgresql+asyncpg://user:p%40w!@db:5432/app", "postgresql://user:p%40w!@db:5432/app"),
        ("postgres+asyncpg://user:pw@db:5432/app?sslmode=require", "postgresql://user:pw@db:5432/app?sslmode=require"),
        ("postgresql+psycopg_async://user:pw@db:5432/app", "postgresql://user:pw@db:5432/app"),
        ("postgres://user:pw@db:5432/app", "postgresql://user:pw@db:5432/app"),
        ("postgresql://user:pw@db:5432/app", "postgresql://user:pw@db:5432/app"),
        ("postgresql+psycopg://user:pw@db:5432/app", "postgresql+psycopg://user:pw@db:5432/app"),
        ("postgresql+psycopg2://user:pw@db:5432/app", "postgresql+psycopg2://user:pw@db:5432/app"),
        ("sqlite:///tmp/test.db", "sqlite:///tmp/test.db"),
    ],
)
def test_normalize_sync_database_url(raw_url: str, expected: str):
    result = normalize_sync_database_url(raw_url)
    rendered = result.render_as_string(hide_password=False) if hasattr(result, "render_as_string") else result
    assert rendered == expected


def test_normalize_sync_database_url_accepts_sqlalchemy_url_object():
    url_obj = make_url("postgresql+asyncpg://user:pw@db:5432/app")
    result = normalize_sync_database_url(url_obj)
    assert result.drivername == "postgresql"
    assert result.password == "pw"


# ---------------------------------------------------------------------------
# Issue #2198: Workflow start reports all missing required agents at once
# ---------------------------------------------------------------------------


def test_workflow_start_reports_single_and_multiple_missing_agents_case_insensitively():
    ws_id = uuid4()
    active_agent = SimpleNamespace(id=10, name="Planner", status="active")
    fake_db = MagicMock()
    fake_db.query.return_value.filter.return_value = [active_agent]

    body_one_missing = {
        "steps": [
            {"id": "plan", "agent": "Planner"},
            {"id": "code", "agent": "Coder"},
            {"id": "code_lower", "agent": "coder"},
        ]
    }
    with pytest.raises(CannotStart, match=r"^There is no active agent called Coder here\.$"):
        _agents(fake_db, ws_id, body_one_missing)

    body_multi_missing = {
        "steps": [
            {"id": "plan", "agent": "Planner"},
            {"id": "code", "agent": "Coder"},
            {"id": "review", "agent": "Reviewer"},
            {"id": "code_again", "agent": "coder"},
            {"id": "sec", "agent": "Security"},
        ]
    }
    with pytest.raises(CannotStart, match=r"^There are no active agents called Coder, Reviewer, Security here\.$"):
        _agents(fake_db, ws_id, body_multi_missing)


# ---------------------------------------------------------------------------
# Issue #2199: platform_get_alerts accessible to workspace admins (not super_admin_only)
# ---------------------------------------------------------------------------


def test_platform_get_alerts_is_workspace_admin_scoped_and_excluded_from_server_keys():
    registry = ActionRegistry()
    register_monitoring_actions(registry)
    action = registry.get("platform_get_alerts")
    assert action is not None
    assert action.admin_only is True
    assert action.super_admin_only is False
    assert "platform_get_alerts" in SERVER_KEY_EXCLUDED_ACTIONS


@pytest.mark.asyncio
async def test_get_alerts_warning_filter_matches_warn_alias():
    from modules.tools.discovery.handlers_monitoring import get_alerts

    captured: dict = {}

    class _FakeExec:
        def fetchall(self):
            return []

    def _exec(stmt, params):
        captured["sql"] = str(stmt)
        captured["params"] = dict(params)
        return _FakeExec()

    fake_db = SimpleNamespace(execute=_exec)
    res = await get_alerts(fake_db, uuid4(), {"severity": "warning", "hours": 24})
    assert res["success"] is True
    assert "severity IN ('warning', 'warn')" in captured["sql"]
