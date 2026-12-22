"""#1110 & #1111: OTel spans for coordinator tick phases, EmbeddingManager, and direct SDK LLM calls.

Proves:
- #1111: Coordinator phases (``mission.plan``, ``mission.verify``, ``mission.consistency``,
  ``mission.join``) emit ``SpanKind.INTERNAL`` spans linked to ``run.config['trace_links']``
  and allow child ``CLIENT`` spans through ``RequestRooted``.
- #1110: ``traced_embedding_call`` / ``EmbeddingManager`` emits ``embeddings {model}`` CLIENT
  spans with ``gen_ai.operation.name == "embeddings"`` (skipping ``embed_once`` cache hits).
- #1110: ``traced_direct_llm_call`` emits ``chat {model}`` CLIENT spans for OpenAI- and
  Anthropic-shaped SDK responses with token counts and finish reasons, plus GenAI metrics.
- Principle 5: No prompt, completion, text, config dump, or exception message ever reaches
  a span or metric; errors record only ``error.type``.
- Off (``OTEL_ENABLED=false``): zero spans, zero ``opentelemetry`` imports, exact behavior.
"""
from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("POSTGRES_HOST", "127.0.0.1")
os.environ.setdefault("POSTGRES_PORT", "59432")
os.environ.setdefault("POSTGRES_DB", "test")

_ORCH = Path(__file__).resolve().parents[1]
if str(_ORCH) not in sys.path:
    sys.path.insert(0, str(_ORCH))

from core.llm.embed_once import embed_once, turn_scope  # noqa: E402
from core.observability import genai, metrics, otel  # noqa: E402
from tests.helpers_otel import fresh_global_providers  # noqa: E402

SECRET = "TOP-SECRET-CONTENT-1110"
TRACEPARENT = "00-11111111111111111111111111111111-2222222222222222-01"


@pytest.fixture
def otel_on(monkeypatch):
    """Fresh global tracer + meter providers using the app's request-rooted sampler."""
    from opentelemetry import trace
    from opentelemetry.sdk.metrics.export import InMemoryMetricReader
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    monkeypatch.setattr(otel.config, "OTEL_ENABLED", True, raising=False)
    exporter = InMemorySpanExporter()
    reader = InMemoryMetricReader()
    provider = otel.build_provider(exporter, 1.0)

    def finished():
        provider.force_flush()
        return exporter.get_finished_spans()

    def metric_points():
        data = reader.get_metrics_data()
        found = {}
        if not data:
            return found
        for rm in data.resource_metrics:
            for scope in rm.scope_metrics:
                for metric in scope.metrics:
                    found[metric.name] = [
                        (dict(p.attributes), p.count, p.sum) for p in metric.data.data_points
                    ]
        return found

    with fresh_global_providers():
        trace.set_tracer_provider(provider)
        metrics._State.provider = metrics._State.instruments = None
        assert metrics.start_metrics(reader=reader) is True
        try:
            yield finished, metric_points
        finally:
            metrics._State.provider.shutdown()
            metrics._State.provider = metrics._State.instruments = None
            provider.shutdown()


def _request():
    from opentelemetry import trace
    from opentelemetry.trace import SpanKind

    return trace.get_tracer("t").start_as_current_span("POST /api/test", kind=SpanKind.SERVER)


def _leaks(finished):
    found = []
    for span in finished:
        values = [*span.attributes.values(), span.status.description or ""]
        values += [v for event in span.events for v in (event.name, *event.attributes.values())]
        found += [(span.name, v) for v in values if SECRET in str(v)]
    return found


def _metric_leaks(points):
    found = []
    for name, entries in points.items():
        for attrs, _count, _sum in entries:
            for value in attrs.values():
                if SECRET in str(value):
                    found.append((name, value))
    return found


# ── off path ─────────────────────────────────────────────────────────────────

def test_off_helpers_import_nothing_and_preserve_behavior():
    script = (
        "import asyncio, sys\n"
        "from types import SimpleNamespace\n"
        "from core.observability import genai\n"
        "run = SimpleNamespace(id='r1', workspace_id='ws-1', config={'trace_links': ['" + TRACEPARENT + "']})\n"
        "with genai.traced_coordinator_phase('plan', run) as s:\n"
        "    assert s is None\n"
        "with genai.traced_direct_llm_call('openai', 'gpt-4o-mini', request_type='t') as outcome:\n"
        "    outcome['response'] = object()\n"
        "class FakeMgr:\n"
        "    @genai.traced_embedding_call\n"
        "    async def aembed(self, text): return [0.1, 0.2]\n"
        "    @genai.traced_embedding_call\n"
        "    def embed(self, text): return [0.3, 0.4]\n"
        "mgr = FakeMgr()\n"
        "assert asyncio.run(mgr.aembed('hi')) == [0.1, 0.2]\n"
        "assert mgr.embed('hi') == [0.3, 0.4]\n"
        "try:\n"
        "    with genai.traced_direct_llm_call('openai', 'gpt-4o-mini', request_type='t'):\n"
        "        raise ValueError('boom')\n"
        "except ValueError as e:\n"
        "    assert str(e) == 'boom'\n"
        "loaded = [m for m in sys.modules if m.startswith('opentelemetry')]\n"
        "assert not loaded, loaded\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "OTEL_ENABLED"}
    done = subprocess.run(
        [sys.executable, "-c", script], cwd=_ORCH, env=env, capture_output=True, text=True, timeout=120,
    )
    assert done.returncode == 0, done.stderr[-2000:]


# ── #1111 coordinator tick phases ────────────────────────────────────────────

@pytest.mark.parametrize("phase", ["plan", "verify", "consistency", "join"])
def test_coordinator_phase_emits_linked_internal_span_and_keeps_child_client_span(otel_on, phase):
    from opentelemetry.trace import SpanKind

    finished, _ = otel_on
    run = SimpleNamespace(
        id="run-42",
        workspace_id="ws-99",
        goal=SECRET,
        config={"trace_links": [TRACEPARENT], "secret_key": SECRET},
    )
    with genai.traced_coordinator_phase(phase, run):
        with genai.traced_direct_llm_call("openai", "gpt-4o-mini", request_type=phase) as outcome:
            outcome["response"] = SimpleNamespace(
                model="gpt-4o-mini-2024",
                choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=SECRET))],
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, prompt_tokens_details=None),
            )

    all_spans = finished()
    [phase_span] = [s for s in all_spans if s.name == f"mission.{phase}"]
    [llm_span] = [s for s in all_spans if s.name == "chat gpt-4o-mini"]

    assert phase_span.kind == SpanKind.INTERNAL
    assert phase_span.parent is None
    assert len(phase_span.links) == 1
    assert f"{phase_span.links[0].context.trace_id:032x}" == "1" * 32
    assert phase_span.links[0].attributes["automatos.link"] == "requested_by"
    assert dict(phase_span.attributes) == {
        "automatos.workspace_id": "ws-99",
        "automatos.mission_run_id": "run-42",
    }
    assert llm_span.kind == SpanKind.CLIENT
    assert llm_span.parent.span_id == phase_span.context.span_id
    assert llm_span.context.trace_id == phase_span.context.trace_id
    assert _leaks(all_spans) == []


def test_coordinator_phase_error_records_type_only(otel_on):
    from opentelemetry.trace import StatusCode

    finished, _ = otel_on
    run = SimpleNamespace(id="r1", workspace_id="ws-1", config={})
    with pytest.raises(RuntimeError, match=SECRET):
        with genai.traced_coordinator_phase("plan", run):
            raise RuntimeError(f"failed with {SECRET}")

    [span] = finished()
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes["error.type"] == "RuntimeError"
    assert span.events == ()
    assert _leaks(finished()) == []


def test_coordinator_phase_ignores_malformed_links(otel_on):
    finished, _ = otel_on
    run = SimpleNamespace(id="r1", workspace_id="ws-1", config={"trace_links": ["bad", 123, TRACEPARENT]})
    with genai.traced_coordinator_phase("verify", run):
        pass
    [span] = finished()
    assert len(span.links) == 1


# ── #1110 EmbeddingManager ───────────────────────────────────────────────────

class _FakeEmbeddingProvider:
    def __init__(self, fail=False):
        self.config = SimpleNamespace(
            provider=SimpleNamespace(value="openai"), model="text-embedding-3-small", dimension=3,
        )
        self.fail = fail
        self.calls = 0

    async def generate_embedding(self, text: str):
        self.calls += 1
        if self.fail:
            raise RuntimeError(f"embed boom {SECRET}")
        return [0.1, 0.2, 0.3]

    def generate_embedding_sync(self, text: str):
        self.calls += 1
        if self.fail:
            raise RuntimeError(f"embed boom {SECRET}")
        return [0.4, 0.5, 0.6]


class _FakeEmbeddingManager:
    """Matches ``EmbeddingManager``'s decorated provider-call seam without loading optional clients."""

    def __init__(self, fail=False):
        self.provider = _FakeEmbeddingProvider(fail=fail)
        self._provider_loaded = True

    def _model_key(self) -> str:
        return "FakeEmbeddingProvider:text-embedding-3-small:3"

    @genai.traced_embedding_call
    async def _call_provider_embedding(self, text: str):
        return await self.provider.generate_embedding(text)

    async def generate_embedding(self, text: str):
        return await embed_once(self._model_key(), text, self._call_provider_embedding)

    @genai.traced_embedding_call
    def _call_provider_embedding_sync(self, text: str):
        return self.provider.generate_embedding_sync(text)

    def generate_embedding_sync(self, text: str):
        return self._call_provider_embedding_sync(text)


def _embedding_manager(fail=False):
    return _FakeEmbeddingManager(fail=fail)


def test_embedding_manager_async_and_sync_emit_client_spans(otel_on):
    from opentelemetry.trace import SpanKind

    finished, points = otel_on
    mgr = _embedding_manager()
    with _request() as req:
        assert asyncio.run(mgr.generate_embedding(SECRET)) == [0.1, 0.2, 0.3]
        assert mgr.generate_embedding_sync(SECRET) == [0.4, 0.5, 0.6]

    embed_spans = [s for s in finished() if s.name == "embeddings text-embedding-3-small"]
    assert len(embed_spans) == 2
    for s in embed_spans:
        assert s.kind == SpanKind.CLIENT
        assert s.parent.span_id == req.get_span_context().span_id
        assert s.attributes["gen_ai.operation.name"] == "embeddings"
        assert s.attributes["gen_ai.provider.name"] == "openai"
        assert s.attributes["gen_ai.request.model"] == "text-embedding-3-small"
        assert "gen_ai.usage.input_tokens" not in s.attributes
    assert _leaks(finished()) == []
    m = points()
    assert "gen_ai.client.operation.duration" in m
    assert m["gen_ai.client.operation.duration"][0][1] == 2
    # Real providers return List[float] with no usage: never emit bogus 0-token points.
    assert "gen_ai.client.token.usage" not in m


def test_embedding_manager_cache_hit_emits_only_one_span(otel_on):
    finished, _ = otel_on
    mgr = _embedding_manager()

    async def run_twice():
        with turn_scope():
            first = await mgr.generate_embedding("same text")
            second = await mgr.generate_embedding("same text")
            return first, second

    with _request():
        a, b = asyncio.run(run_twice())
    assert a == b == [0.1, 0.2, 0.3]
    assert mgr.provider.calls == 1
    embed_spans = [s for s in finished() if s.name.startswith("embeddings ")]
    assert len(embed_spans) == 1


def test_embedding_call_records_reported_input_tokens_and_error_type_only(otel_on):
    from opentelemetry.trace import StatusCode

    finished, points = otel_on

    class _Mgr:
        provider = SimpleNamespace(
            config=SimpleNamespace(provider=SimpleNamespace(value="openrouter"), model="qwen-embed", dimension=3),
        )

        @genai.traced_embedding_call
        async def embed_with_usage(self, text):
            return SimpleNamespace(usage=SimpleNamespace(prompt_tokens=42))

    with _request():
        asyncio.run(_Mgr().embed_with_usage(SECRET))
    [ok_span] = [s for s in finished() if s.name == "embeddings qwen-embed"]
    assert ok_span.attributes["gen_ai.usage.input_tokens"] == 42
    # Embeddings record only input token usage (never output=0).
    tok_points = points()["gen_ai.client.token.usage"]
    assert [(p[0]["gen_ai.token.type"], p[2]) for p in tok_points] == [("input", 42)]

    failing = _embedding_manager(fail=True)
    with _request(), pytest.raises(RuntimeError, match=SECRET):
        asyncio.run(failing.generate_embedding(SECRET))
    [err_span] = [s for s in finished() if s.name == "embeddings text-embedding-3-small"]
    assert err_span.status.status_code == StatusCode.ERROR
    assert err_span.attributes["error.type"] == "RuntimeError"
    assert err_span.events == ()
    assert _leaks(finished()) == []


# ── #1110 direct SDK LLM calls ───────────────────────────────────────────────

def test_traced_direct_llm_call_openai_response(otel_on):
    from opentelemetry.trace import SpanKind

    finished, points = otel_on
    resp = SimpleNamespace(
        model="gpt-4o-mini-2026-01-01",
        choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=SECRET))],
        usage=SimpleNamespace(
            prompt_tokens=100,
            completion_tokens=25,
            prompt_tokens_details=SimpleNamespace(cached_tokens=40),
        ),
    )
    with _request() as req:
        with genai.traced_direct_llm_call(
            "openai", "gpt-4o-mini", request_type="image_description", workspace_id="ws-7",
        ) as outcome:
            outcome["response"] = resp

    [call] = [s for s in finished() if s.name == "chat gpt-4o-mini"]
    assert call.kind == SpanKind.CLIENT
    assert call.parent.span_id == req.get_span_context().span_id
    assert dict(call.attributes) == {
        "gen_ai.operation.name": "chat",
        "gen_ai.provider.name": "openai",
        "gen_ai.request.model": "gpt-4o-mini",
        "gen_ai.response.model": "gpt-4o-mini-2026-01-01",
        "gen_ai.response.finish_reasons": ("stop",),
        "gen_ai.usage.input_tokens": 100,
        "gen_ai.usage.output_tokens": 25,
        "gen_ai.usage.cache_read.input_tokens": 40,
        "automatos.llm.request_type": "image_description",
        "automatos.workspace_id": "ws-7",
    }
    assert _leaks(finished()) == []
    m = points()
    assert sorted(m["gen_ai.client.token.usage"], key=lambda p: p[0]["gen_ai.token.type"]) == [
        ({
            "gen_ai.operation.name": "chat", "gen_ai.provider.name": "openai",
            "gen_ai.request.model": "gpt-4o-mini", "gen_ai.response.model": "gpt-4o-mini-2026-01-01",
            "automatos.llm.request_type": "image_description", "gen_ai.token.type": "input",
        }, 1, 100),
        ({
            "gen_ai.operation.name": "chat", "gen_ai.provider.name": "openai",
            "gen_ai.request.model": "gpt-4o-mini", "gen_ai.response.model": "gpt-4o-mini-2026-01-01",
            "automatos.llm.request_type": "image_description", "gen_ai.token.type": "output",
        }, 1, 25),
    ]
    assert _metric_leaks(m) == []


def test_traced_direct_llm_call_anthropic_response(otel_on):
    finished, _ = otel_on
    resp = SimpleNamespace(
        model="claude-haiku-4-5-20251001",
        stop_reason="end_turn",
        content=[SimpleNamespace(type="text", text=SECRET)],
        usage=SimpleNamespace(
            input_tokens=80,
            output_tokens=20,
            cache_read_input_tokens=15,
            cache_creation_input_tokens=5,
        ),
    )
    with _request():
        with genai.traced_direct_llm_call(
            "anthropic", "claude-haiku-4-5", request_type="plugin_security_scan",
        ) as outcome:
            outcome["response"] = resp

    [call] = [s for s in finished() if s.name == "chat claude-haiku-4-5"]
    assert call.attributes["gen_ai.provider.name"] == "anthropic"
    assert call.attributes["gen_ai.response.model"] == "claude-haiku-4-5-20251001"
    assert call.attributes["gen_ai.response.finish_reasons"] == ("end_turn",)
    assert call.attributes["gen_ai.usage.input_tokens"] == 80
    assert call.attributes["gen_ai.usage.output_tokens"] == 20
    assert call.attributes["gen_ai.usage.cache_read.input_tokens"] == 15
    assert call.attributes["gen_ai.usage.cache_creation.input_tokens"] == 5
    assert _leaks(finished()) == []


def test_traced_direct_llm_call_error_and_tracing_fault(otel_on, monkeypatch):
    from opentelemetry.trace import StatusCode

    finished, points = otel_on
    with _request(), pytest.raises(ValueError, match=SECRET):
        with genai.traced_direct_llm_call("openrouter", "m1", request_type="memory_consolidation"):
            raise ValueError(f"bad response {SECRET}")

    [err] = [s for s in finished() if s.name == "chat m1"]
    assert err.status.status_code == StatusCode.ERROR
    assert err.attributes["error.type"] == "ValueError"
    assert err.events == ()
    assert _leaks(finished()) == []
    assert "gen_ai.client.token.usage" not in points()

    def broken(_resp):
        raise RuntimeError("boom")

    monkeypatch.setattr(genai, "_direct_response_attributes", broken)
    with _request():
        with genai.traced_direct_llm_call("openai", "m2", request_type="image_description") as outcome:
            outcome["response"] = SimpleNamespace(model="m2")
    assert [s.name for s in finished() if s.name == "chat m2"] == ["chat m2"]


def test_coordinator_phase_uses_pre_extracted_trace_links_tuple(otel_on):
    finished, _ = otel_on

    class _NoConfig:
        id = "r-snap"
        workspace_id = "ws-snap"
        trace_links = (TRACEPARENT,)

        @property
        def config(self):
            raise AssertionError("must not touch expired ORM run.config when trace_links tuple is present")

    with genai.traced_coordinator_phase("verify", _NoConfig()):
        pass
    [span] = finished()
    assert len(span.links) == 1
    assert f"{span.links[0].context.trace_id:032x}" == "1" * 32


class _BrokenSpan:
    def set_attribute(self, *_args, **_kwargs):
        raise RuntimeError("set_attribute fault")

    def set_attributes(self, *_args, **_kwargs):
        raise RuntimeError("set_attributes fault")

    def set_status(self, *_args, **_kwargs):
        raise RuntimeError("set_status fault")


class _BrokenCM:
    def __init__(self, fail_enter=False, fail_exit=False):
        self.fail_enter = fail_enter
        self.fail_exit = fail_exit

    def __enter__(self):
        if self.fail_enter:
            raise RuntimeError("enter fault")
        return _BrokenSpan()

    def __exit__(self, *_exc):
        if self.fail_exit:
            raise RuntimeError("exit fault")
        return False


class _BrokenTracer:
    def __init__(self, mode):
        self.mode = mode

    def start_as_current_span(self, *_args, **_kwargs):
        if self.mode == "start":
            raise RuntimeError("start_as_current_span fault")
        return _BrokenCM(fail_enter=(self.mode == "enter"), fail_exit=(self.mode == "exit"))


def test_tracing_faults_never_break_or_mask_caller_exceptions(otel_on, monkeypatch):
    from opentelemetry import trace

    monkeypatch.setattr(metrics, "record_llm_call", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("metrics")))
    monkeypatch.setattr("core.observability.work_links.span_links",
                        lambda _tp: (_ for _ in ()).throw(RuntimeError("links fault")))

    for mode in ("start", "enter", "exit", "span_methods"):
        monkeypatch.setattr(trace, "get_tracer", lambda _name, m=mode: _BrokenTracer(m))
        run = SimpleNamespace(id="r1", workspace_id="ws-1", config={"trace_links": [TRACEPARENT]})
        # Success path must survive every tracing fault.
        with genai.traced_coordinator_phase("plan", run):
            result = "ok"
        assert result == "ok"
        with genai.traced_direct_llm_call("openai", "m", request_type="t") as outcome:
            outcome["response"] = SimpleNamespace(model="m")
        # Caller exception must propagate unmasked.
        with pytest.raises(KeyError, match="caller-error"):
            with genai.traced_direct_llm_call("openai", "m", request_type="t"):
                raise KeyError("caller-error")
        with pytest.raises(ValueError, match="phase-error"):
            with genai.traced_coordinator_phase("join", run):
                raise ValueError("phase-error")


def test_safe_token_count_and_usage_edge_cases():
    assert genai._safe_token_count(0) == 0
    assert genai._safe_token_count(42) == 42
    assert genai._safe_token_count(42.0) == 42
    for bad in (None, True, False, -1, -0.1, float("nan"), float("inf"), float("-inf"), "10"):
        assert genai._safe_token_count(bad) is None

    # Explicit 0 on input_tokens must NOT fall through to prompt_tokens.
    usage_dict = {
        "input_tokens": 0,
        "prompt_tokens": 99,
        "output_tokens": False,
        "completion_tokens": 7,
        "prompt_tokens_details": {"cached_tokens": 11},
        "cache_creation_input_tokens": -3,
    }
    assert genai._extract_usage_counts(usage_dict) == (0, None, 11, None)

    usage_obj = SimpleNamespace(
        input_tokens=0,
        prompt_tokens=99,
        output_tokens=float("nan"),
        completion_tokens=7,
        cache_read_input_tokens=None,
        cache_read_tokens=None,
        prompt_tokens_details=SimpleNamespace(cached_tokens=11),
        cache_creation_input_tokens=float("inf"),
        cache_write_tokens=4,
    )
    assert genai._extract_usage_counts(usage_obj) == (0, None, 11, None)

    # Dict and object agree on cache_read_tokens / cache_write_tokens.
    assert genai._extract_usage_counts({"cache_read_tokens": 5, "cache_write_tokens": 2}) == (None, None, 5, 2)
    assert genai._extract_usage_counts(SimpleNamespace(cache_read_tokens=5, cache_write_tokens=2)) == (None, None, 5, 2)

    # Embedding explicit 0 preserved; bool/negative rejected.
    assert genai._embedding_input_tokens(SimpleNamespace(usage={"prompt_tokens": 0, "total_tokens": 99})) == 0
    assert genai._embedding_input_tokens(SimpleNamespace(usage={"prompt_tokens": True})) is None
    assert genai._embedding_input_tokens(SimpleNamespace(usage={"prompt_tokens": -5})) is None

    # Non-string model/finish_reason are ignored (no MagicMock repr leaks).
    attrs, in_tok, out_tok = genai._direct_response_attributes(SimpleNamespace(
        model=12345, stop_reason=object(), finish_reason=False,
        choices=[SimpleNamespace(finish_reason=object())], usage=None,
    ))
    assert attrs == {} and in_tok is None and out_tok is None


def _load_module_file(name: str, rel_path: str, monkeypatch):
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, _ORCH / rel_path)
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, mod)
    spec.loader.exec_module(mod)
    return mod


def test_real_direct_llm_callers_emit_expected_spans(otel_on, monkeypatch):
    finished, _ = otel_on

    # 1. plugin_security_scanner._call_anthropic_scan
    scanner = _load_module_file("_test_scanner", "core/services/plugin_security_scanner.py", monkeypatch)
    anth_resp = SimpleNamespace(
        model="claude-haiku-4-5-20251001",
        stop_reason="end_turn",
        usage=SimpleNamespace(input_tokens=50, output_tokens=10,
                              cache_read_input_tokens=0, cache_creation_input_tokens=0),
    )
    fake_anthropic_client = SimpleNamespace(
        messages=SimpleNamespace(create=lambda **_kw: anth_resp),
    )
    with _request():
        got = asyncio.run(scanner._call_anthropic_scan(fake_anthropic_client, "claude-haiku-4-5", SECRET))
    assert got is anth_resp
    [s_scan] = [s for s in finished() if s.attributes.get("automatos.llm.request_type") == "plugin_security_scan"]
    assert s_scan.attributes["gen_ai.provider.name"] == "anthropic"
    assert s_scan.attributes["gen_ai.request.model"] == "claude-haiku-4-5"
    assert s_scan.attributes["gen_ai.usage.input_tokens"] == 50

    # 2. multimodal processors.ImageProcessor._generate_image_description
    processors = _load_module_file("_test_processors", "modules/rag/ingestion/multimodal/processors.py", monkeypatch)
    monkeypatch.setattr(processors, "config", SimpleNamespace(LLM_MODEL="gpt-4o-vision-test"))
    policy_mod = SimpleNamespace(DisallowedModelError=RuntimeError, check_install_provider=lambda _p: (True, ""))
    monkeypatch.setitem(sys.modules, "core.llm.model_policy_install", policy_mod)
    img_resp = SimpleNamespace(
        model="gpt-4o-vision-test-v1",
        choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=f"desc {SECRET}"))],
        usage=SimpleNamespace(prompt_tokens=30, completion_tokens=8, prompt_tokens_details=None),
    )
    fake_img = SimpleNamespace(size=(10, 10), save=lambda buf, format="PNG": buf.write(b"png"))
    fake_openai = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_kw: img_resp)))
    with _request():
        desc = processors.ImageProcessor(openai_client=fake_openai)._generate_image_description(fake_img)
    assert desc == f"desc {SECRET}"
    [s_img] = [s for s in finished() if s.attributes.get("automatos.llm.request_type") == "image_description"]
    assert s_img.attributes["gen_ai.provider.name"] == "openai"
    assert s_img.attributes["gen_ai.request.model"] == "gpt-4o-vision-test"
    assert s_img.attributes["gen_ai.usage.output_tokens"] == 8

    # 3. api/memory_stats._consolidated_content
    fake_mem_resp = SimpleNamespace(
        model="openrouter-test-v1",
        choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=f"summary {SECRET}"))],
        usage=SimpleNamespace(prompt_tokens=20, completion_tokens=6, prompt_tokens_details=None),
    )
    fake_openai_mod = SimpleNamespace(
        OpenAI=lambda **_kw: SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_kw: fake_mem_resp)),
        ),
    )
    policy_mod.enforce_install_chat_model = lambda *_a, **_kw: None
    monkeypatch.setitem(sys.modules, "openai", fake_openai_mod)
    fake_cfg = SimpleNamespace(
        LLM_MODEL="or-model-test",
        OPENROUTER_API_KEY="test-key",
        OPENROUTER_BASE_URL="https://example.invalid",
    )
    monkeypatch.setattr("config.config", fake_cfg)
    # Stub heavy transitive imports only for loading api/memory_stats.py in minimal .venv.
    for mod_name, attrs in (
        ("core.database.database", {"get_db": lambda: None}),
        ("modules.memory.health", {"memory_status": None, "search_effectiveness": None}),
        ("modules.memory.models", {"MemoryShortTerm": object}),
        ("core.auth.hybrid", {"get_request_context_hybrid": lambda: None}),
        ("core.auth.dependencies", {"RequestContext": object}),
        ("core.auth.super_admin", {"require_super_admin": lambda: None}),
        ("api.memory_standing_rules", {"lists_the_viewers_rules": lambda fn: fn}),
        ("core.security.memory_audience", {"one_audience_only": lambda fn: fn, "shared_audience": lambda *a: {}}),
        ("services.memory_reader", {"caller_reads": None}),
    ):
        monkeypatch.setitem(sys.modules, mod_name, SimpleNamespace(**attrs))
    mem_stats = _load_module_file("_test_memory_stats", "api/memory_stats.py", monkeypatch)
    with _request():
        out = asyncio.run(mem_stats._consolidated_content("summarise", [SECRET, "b"], workspace_id="ws-mem"))
    assert out == f"summary {SECRET}"
    [s_mem] = [s for s in finished() if s.attributes.get("automatos.llm.request_type") == "memory_consolidation"]
    assert s_mem.attributes["gen_ai.provider.name"] == "openrouter"
    assert s_mem.attributes["gen_ai.request.model"] == "or-model-test"
    assert s_mem.attributes["automatos.workspace_id"] == "ws-mem"
    assert s_mem.attributes["gen_ai.usage.input_tokens"] == 20
    assert _leaks(finished()) == []


def test_real_embedding_manager_when_clients_importable(otel_on):
    pytest.importorskip("cachetools")
    from core.llm.clients.base import EmbeddingConfig, EmbeddingProvider
    from core.llm.embedding_manager import EmbeddingManager

    mgr = EmbeddingManager()
    prov = _FakeEmbeddingProvider()
    prov.config = EmbeddingConfig(
        provider=EmbeddingProvider.OPENAI, model="text-embedding-3-small", dimension=3,
    )
    mgr.provider = prov
    mgr._provider_loaded = True

    finished, _ = otel_on
    with _request():
        assert asyncio.run(mgr.generate_embedding(SECRET)) == [0.1, 0.2, 0.3]
        assert mgr.generate_embedding_sync(SECRET) == [0.4, 0.5, 0.6]
    assert len([s for s in finished() if s.name == "embeddings text-embedding-3-small"]) == 2


def test_all_sites_are_wired():
    sources = {
        path: (_ORCH / path).read_text(encoding="utf-8")
        for path in (
            "services/coordinator_service.py",
            "modules/coordination/reconciler.py",
            "core/llm/embedding_manager.py",
            "api/memory_stats.py",
            "core/services/plugin_security_scanner.py",
            "modules/rag/ingestion/multimodal/processors.py",
        )
    }
    assert 'traced_coordinator_phase("plan", run)' in sources["services/coordinator_service.py"]
    assert 'traced_coordinator_phase("consistency", run)' in sources["services/coordinator_service.py"]
    assert 'traced_coordinator_phase("join", run)' in sources["services/coordinator_service.py"]
    assert 'traced_coordinator_phase("verify", run_snapshot)' in sources["modules/coordination/reconciler.py"]
    assert "trace_links=links_of(" in sources["modules/coordination/reconciler.py"]
    assert "@traced_embedding_call" in sources["core/llm/embedding_manager.py"]
    assert "self._call_provider_embedding(text)" in sources["core/llm/embedding_manager.py"]
    assert "workspace_id=workspace_id" in sources["api/memory_stats.py"]
    assert "traced_direct_llm_call(" in sources["api/memory_stats.py"]
    assert "traced_direct_llm_call(" in sources["core/services/plugin_security_scanner.py"]
    assert "traced_direct_llm_call(" in sources["modules/rag/ingestion/multimodal/processors.py"]
