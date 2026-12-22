"""PRD-256 O3 (#847): one GenAI span per LLM call, at the ``LLMManager`` chokepoint.

:func:`traced_llm_call` wraps ``LLMManager.generate_response`` and
``generate_response_sync``, so every call, whatever the provider or lane, is one
``chat {model}`` CLIENT span under the request that made it, per the OpenTelemetry
GenAI semantic conventions. It records the provider, the requested and answering model,
the tokens (cache reads and writes too), the finish reason and the call's cost (the
provider's figure, or the estimate). The provider's own HTTP call (O2a) is its child.

Private by default (Principle 5): no prompt, completion, reasoning, tool argument or
error message goes on the span, only shape and counts. Off (``OTEL_ENABLED=false``),
the wrapper calls straight through and nothing from ``opentelemetry`` is imported.
A call with no request around it (a Mission step, a heartbeat) starts no trace: the
request-rooted sampler drops a CLIENT span with no parent, and O4 gives that work its own.
"""
from __future__ import annotations

import asyncio
import contextlib
import functools
import logging
import math
import time
from typing import Any, Callable, Dict, Iterator, Optional, Tuple

from core.observability.otel import ATTR_WORKSPACE_ID, tracing_enabled

logger = logging.getLogger(__name__)

TRACER_NAME = "automatos.llm"
OPERATION = "chat"

ATTR_AGENT_ID = "automatos.agent_id"
ATTR_REQUEST_TYPE = "automatos.llm.request_type"
ATTR_BYOK = "automatos.llm.byok"
ATTR_STREAMED = "automatos.llm.streamed"
ATTR_TOOL_CALLS = "automatos.llm.tool_calls"
ATTR_COST_USD = "automatos.llm.cost_usd"
ATTR_COST_SOURCE = "automatos.llm.cost_source"

# Automatos' provider names that differ from gen_ai.provider.name's well-known values;
# any other provider (openai, anthropic, deepseek, openrouter, nvidia…) keeps its own.
_PROVIDER_NAMES = {"google": "gcp.gemini", "azure": "azure.ai.openai", "aws_bedrock": "aws.bedrock",
                   "grok": "x_ai"}


def provider_name(provider: Any) -> str:
    """``gen_ai.provider.name`` for an ``LLMProvider`` (or its value)."""
    value = str(getattr(provider, "value", provider) or "unknown")
    return _PROVIDER_NAMES.get(value, value)


def _attribution(manager: Any) -> Dict[str, Any]:
    """Who the call is for, as ``LLMManager._track_usage`` attributes it: the task's
    usage scope over what the manager was built with."""
    from core.llm.usage_context import current_usage_scope

    scope = current_usage_scope()
    ctx = getattr(manager, "_tracking_ctx", None) or {}
    found = {
        ATTR_WORKSPACE_ID: ctx.get("workspace_id") or scope.get("workspace_id"),
        ATTR_AGENT_ID: ctx.get("agent_id") or scope.get("agent_id"),
        ATTR_REQUEST_TYPE: scope.get("request_type") or ctx.get("request_type") or manager.service_name,
    }
    attrs: Dict[str, Any] = {key: str(value) for key, value in found.items() if value}
    attrs[ATTR_BYOK] = bool(ctx.get("is_byok"))
    return attrs


def request_attributes(manager: Any) -> Dict[str, Any]:
    """The span's attributes before the call: the operation, provider, model and attribution."""
    config = manager.config
    return {
        "gen_ai.operation.name": OPERATION,
        "gen_ai.provider.name": provider_name(config.provider),
        "gen_ai.request.model": config.model or "unknown",
        **_attribution(manager),
    }


def response_attributes(manager: Any, response: Any) -> Dict[str, Any]:
    """The span's attributes after the call: the answering model, finish reason, tokens and cost."""
    from core.llm.usage_counts import usage_counts

    counts = usage_counts(response)
    cost_usd, cost_source = manager.call_cost(counts.input_tokens, counts.output_tokens, counts.reported_cost)
    attrs: Dict[str, Any] = {
        "gen_ai.usage.input_tokens": counts.input_tokens,
        "gen_ai.usage.output_tokens": counts.output_tokens,
        "gen_ai.usage.cache_read.input_tokens": counts.cache_read_tokens,
        "gen_ai.usage.cache_creation.input_tokens": counts.cache_write_tokens,
        ATTR_COST_USD: float(cost_usd),
        ATTR_COST_SOURCE: cost_source,
        ATTR_TOOL_CALLS: len(getattr(response, "tool_calls", None) or []),
    }
    if getattr(response, "model", None):
        attrs["gen_ai.response.model"] = str(response.model)
    if getattr(response, "finish_reason", None):
        attrs["gen_ai.response.finish_reasons"] = [str(response.finish_reason)]
    return attrs


def _guarded(build: Callable[..., Dict[str, Any]], *args: Any) -> Dict[str, Any]:
    """An attribute builder's result, or none: a tracing fault never fails the call (Principle 2)."""
    try:
        return build(*args)
    except Exception:  # noqa: BLE001 — logged; the LLM call goes on without these attributes
        logger.debug("[otel] GenAI span attributes skipped", exc_info=True)
        return {}


@contextlib.contextmanager
def _llm_span(manager: Any, streamed: bool) -> Iterator[Any]:
    """The call's CLIENT span, current while the call runs. A failure sets ``error.type``
    to the exception's class and the status to ERROR; its message is not recorded."""
    from opentelemetry import trace
    from opentelemetry.trace import SpanKind, Status, StatusCode

    attrs = _guarded(request_attributes, manager)
    attrs[ATTR_STREAMED] = streamed
    name = f"{OPERATION} {attrs.get('gen_ai.request.model', 'unknown')}"
    with trace.get_tracer(TRACER_NAME).start_as_current_span(
            name, kind=SpanKind.CLIENT, attributes=attrs, record_exception=False,
            set_status_on_exception=False) as span:
        try:
            yield span
        except BaseException as exc:
            span.set_attribute("error.type", type(exc).__qualname__)
            span.set_status(Status(StatusCode.ERROR, type(exc).__qualname__))
            raise


# The span attributes the GenAI metrics carry (O5): low-cardinality only.
_METRIC_ATTRIBUTES = ("gen_ai.operation.name", "gen_ai.provider.name", "gen_ai.request.model",
                      "gen_ai.response.model", ATTR_REQUEST_TYPE, "error.type")


def _record_metrics(manager: Any, outcome: Dict[str, Any], seconds: float) -> None:
    """The call's GenAI metrics, from what its span knows (a fault is logged, never raised)."""
    try:
        from core.llm.usage_counts import usage_counts
        from core.observability.metrics import record_llm_call

        known = {**_guarded(request_attributes, manager), **outcome}  # a fault here never loses the metric
        counts = usage_counts(outcome.get("response"))
        record_llm_call({key: known[key] for key in _METRIC_ATTRIBUTES if key in known}, seconds,
                        counts.input_tokens, counts.output_tokens)
    except Exception:  # noqa: BLE001 — logged; the call's result stands
        logger.debug("[otel] GenAI metrics skipped", exc_info=True)


@contextlib.contextmanager
def _llm_call(manager: Any, streamed: bool) -> Iterator[Tuple[Any, Dict[str, Any]]]:
    """The call's span, and its metrics when it ends (``outcome`` gets the response)."""
    started, outcome = time.monotonic(), {}
    try:
        with _llm_span(manager, streamed) as span:
            yield span, outcome
    except BaseException as exc:
        outcome["error.type"] = type(exc).__qualname__
        raise
    finally:
        _record_metrics(manager, outcome, time.monotonic() - started)


def _answered(span: Any, outcome: Dict[str, Any], manager: Any, response: Any) -> Any:
    attrs = _guarded(response_attributes, manager, response)
    span.set_attributes(attrs)
    outcome["response"] = response
    if "gen_ai.response.model" in attrs:
        outcome["gen_ai.response.model"] = attrs["gen_ai.response.model"]
    return response


def traced_llm_call(call: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap an ``LLMManager`` call method (async or sync) in its GenAI span and metrics."""
    if asyncio.iscoroutinefunction(call):
        @functools.wraps(call)
        async def traced(manager: Any, *args: Any, **kwargs: Any) -> Any:
            if not tracing_enabled():
                return await call(manager, *args, **kwargs)
            on_delta = kwargs.get("on_delta", args[2] if len(args) > 2 else None)  # (messages, tools, on_delta)
            with _llm_call(manager, streamed=on_delta is not None) as (span, outcome):
                return _answered(span, outcome, manager, await call(manager, *args, **kwargs))
        return traced

    @functools.wraps(call)
    def traced_sync(manager: Any, *args: Any, **kwargs: Any) -> Any:
        if not tracing_enabled():
            return call(manager, *args, **kwargs)
        with _llm_call(manager, streamed=False) as (span, outcome):
            return _answered(span, outcome, manager, call(manager, *args, **kwargs))
    return traced_sync


# ── PRD-256 O4: one span per agent run ───────────────────────────────────────

AGENT_OPERATION = "invoke_agent"
ATTR_LANE = "automatos.lane"
ATTR_EXECUTION = "automatos.execution_id"


def _agent_of(factory: Any, agent: Any) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """The agent's id, name and workspace: from its runtime, or (an id) the factory's active agents."""
    runtime = agent if hasattr(agent, "agent_id") else (getattr(factory, "active_agents", None) or {}).get(agent)
    agent_id = getattr(runtime, "agent_id", agent)
    name = getattr(getattr(runtime, "metadata", None), "name", None)
    workspace = getattr(runtime, "workspace_id", None)
    return tuple(str(value) if value else None for value in (agent_id, name, workspace))


def agent_attributes(factory: Any, agent: Any, context: Any) -> Dict[str, Any]:
    """The run's attributes: the operation, the agent, and the lane and work it runs for."""
    from core.llm.usage_context import execution_ref_for_context, lane_for_context

    agent_id, name, workspace = _agent_of(factory, agent)
    from_context = context.get("workspace_id") if isinstance(context, dict) else None
    found = {
        "gen_ai.operation.name": AGENT_OPERATION,
        "gen_ai.agent.id": agent_id,
        "gen_ai.agent.name": name,
        ATTR_LANE: lane_for_context(context),
        ATTR_EXECUTION: execution_ref_for_context(context),
        ATTR_WORKSPACE_ID: workspace or from_context,
    }
    return {key: str(value) for key, value in found.items() if value}


def _agent_failed(result: Any) -> bool:
    return isinstance(result, dict) and (result.get("status") == "error" or result.get("success") is False)


@contextlib.contextmanager
def _agent_span(factory: Any, agent: Any, context: Any) -> Iterator[Any]:
    """The run's INTERNAL span: the request's child inside one, else the root of a trace of its
    own, linked to where the work was asked for (``work_links``)."""
    from opentelemetry import trace
    from opentelemetry.trace import SpanKind, Status, StatusCode

    from core.observability.work_links import pending_links, span_links

    attrs = _guarded(agent_attributes, factory, agent, context)
    name = f"{AGENT_OPERATION} {attrs.get('gen_ai.agent.name') or attrs.get('gen_ai.agent.id', '')}".strip()
    try:
        links = span_links(pending_links())
    except Exception:  # noqa: BLE001 — logged; the run starts unlinked
        logger.debug("[otel] work links skipped", exc_info=True)
        links = []
    with trace.get_tracer(TRACER_NAME).start_as_current_span(
            name, kind=SpanKind.INTERNAL, attributes=attrs, links=links, record_exception=False,
            set_status_on_exception=False) as span:
        try:
            yield span
        except BaseException as exc:
            span.set_attribute("error.type", type(exc).__qualname__)
            span.set_status(Status(StatusCode.ERROR, type(exc).__qualname__))
            raise


def _note_run(span: Any, factory: Any, agent: Any, result: Any) -> None:
    """After the run: the agent's name (an id is activated by the run) and whether it failed."""
    from opentelemetry.trace import Status, StatusCode

    _, name, workspace = _agent_of(factory, agent)
    if name:
        span.set_attribute("gen_ai.agent.name", name)
        span.update_name(f"{AGENT_OPERATION} {name}")
    if workspace:
        span.set_attribute(ATTR_WORKSPACE_ID, workspace)
    if _agent_failed(result):
        span.set_attribute("error.type", "agent_error")
        span.set_status(Status(StatusCode.ERROR, "agent_error"))


def traced_agent_run(run: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap ``AgentFactory.execute_with_prompt``: every agent run, whatever the lane
    (chat, a board ticket, a Mission step, a heartbeat), is one ``invoke_agent`` span,
    and the run's LLM calls, tools and queries are its children."""
    @functools.wraps(run)
    async def traced(factory: Any, agent: Any, prompt: Any, *args: Any, **kwargs: Any) -> Any:
        if not tracing_enabled():
            return await run(factory, agent, prompt, *args, **kwargs)
        context = kwargs.get("context", args[1] if len(args) > 1 else None)  # (system_prompt, context, ...)
        with _agent_span(factory, agent, context) as span:
            result = await run(factory, agent, prompt, *args, **kwargs)
            try:
                _note_run(span, factory, agent, result)
            except Exception:  # noqa: BLE001 — logged; the run's result is returned as it is
                logger.debug("[otel] agent span result skipped", exc_info=True)
            return result
    return traced


# ── #1111: coordinator tick phase spans ──────────────────────────────────────

ATTR_MISSION_RUN_ID = "automatos.mission_run_id"


def _mission_phase_attributes(run: Any) -> Dict[str, Any]:
    """Low-cardinality attributes for a coordinator phase span (no config dump, no text)."""
    found = {
        ATTR_WORKSPACE_ID: getattr(run, "workspace_id", None),
        ATTR_MISSION_RUN_ID: getattr(run, "id", None),
    }
    return {key: str(value) for key, value in found.items() if value}


def _mission_phase_links(run: Any) -> list:
    """Span links from pre-extracted ``run.trace_links`` or ``run.config['trace_links']``."""
    try:
        from core.observability.work_links import links_of, span_links

        pre = getattr(run, "trace_links", None)
        traceparents = pre if isinstance(pre, tuple) else links_of(getattr(run, "config", None))
        return span_links(traceparents)
    except Exception:  # noqa: BLE001 — logged; the phase runs unlinked
        logger.debug("[otel] mission phase links skipped", exc_info=True)
        return []


def _span_kind(kind_name: str) -> Any:
    try:
        from opentelemetry.trace import SpanKind

        return getattr(SpanKind, kind_name)
    except Exception:  # noqa: BLE001 — logged; caller runs untraced
        logger.debug("[otel] SpanKind lookup skipped", exc_info=True)
        return None


def _mark_span_error(span: Any, exc: BaseException) -> None:
    if span is None:
        return
    try:
        from opentelemetry.trace import Status, StatusCode

        error_type = type(exc).__qualname__
        span.set_attribute("error.type", error_type)
        span.set_status(Status(StatusCode.ERROR, error_type))
    except Exception:  # noqa: BLE001 — logged; caller's exception propagates untouched
        logger.debug("[otel] span error recording skipped", exc_info=True)


def _safe_exit_span(cm: Any, exc_info: tuple) -> None:
    if cm is None:
        return
    try:
        cm.__exit__(*exc_info)
    except Exception:  # noqa: BLE001 — logged; caller's result or exception stands
        logger.debug("[otel] span exit skipped", exc_info=True)


@contextlib.contextmanager
def _error_typed_span(
    name: str, kind: Any, attrs: Dict[str, Any], links: Optional[list] = None,
) -> Iterator[Any]:
    """Open a span that records only ``error.type`` on exception (Principles 2 & 5)."""
    cm = span = None
    if kind is not None:
        try:
            from opentelemetry import trace

            cm = trace.get_tracer(TRACER_NAME).start_as_current_span(
                name, kind=kind, attributes=attrs, links=links or [],
                record_exception=False, set_status_on_exception=False,
            )
            span = cm.__enter__()
        except Exception:  # noqa: BLE001 — logged; caller runs untraced
            logger.debug("[otel] span creation skipped", exc_info=True)
            cm = span = None
    exc_info: tuple = (None, None, None)
    try:
        yield span
    except BaseException as exc:
        exc_info = (type(exc), exc, exc.__traceback__)
        _mark_span_error(span, exc)
        raise
    finally:
        _safe_exit_span(cm, exc_info)


@contextlib.contextmanager
def traced_coordinator_phase(phase: str, run: Any) -> Iterator[Any]:
    """INTERNAL span ``mission.{phase}`` linked to the mission run's ``trace_links``.

    Off (``OTEL_ENABLED=false``): yields ``None`` without importing ``opentelemetry``.
    """
    if not tracing_enabled():
        yield None
        return
    attrs = _guarded(_mission_phase_attributes, run)
    links = _mission_phase_links(run)
    with _error_typed_span(f"mission.{phase}", _span_kind("INTERNAL"), attrs, links=links) as span:
        yield span


# ── #1110: embedding and direct SDK LLM spans ────────────────────────────────

EMBEDDING_OPERATION = "embeddings"


def _safe_token_count(val: Any) -> Optional[int]:
    """Non-negative int token count, rejecting bool, non-finite floats, and negatives."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, float) and not math.isfinite(val):
        return None
    if not isinstance(val, (int, float)):
        return None
    return int(val) if val >= 0 else None


def _first_present(source: Any, *keys: str) -> Any:
    """First key/attribute whose value is not ``None`` (preserves explicit ``0``)."""
    is_dict = isinstance(source, dict)
    for key in keys:
        val = source.get(key) if is_dict else getattr(source, key, None)
        if val is not None:
            return val
    return None


def _embedding_attributes(manager: Any) -> Dict[str, Any]:
    """Pre-call attributes for an ``EmbeddingManager`` call (shape and IDs only)."""
    from core.llm.usage_context import current_usage_scope

    provider_obj = getattr(manager, "provider", None)
    cfg = getattr(provider_obj, "config", None)
    model = getattr(cfg, "model", None) or "unknown"
    attrs: Dict[str, Any] = {
        "gen_ai.operation.name": EMBEDDING_OPERATION,
        "gen_ai.provider.name": provider_name(getattr(cfg, "provider", None)),
        "gen_ai.request.model": str(model),
    }
    scope = current_usage_scope()
    if scope.get("workspace_id"):
        attrs[ATTR_WORKSPACE_ID] = str(scope["workspace_id"])
    if scope.get("request_type"):
        attrs[ATTR_REQUEST_TYPE] = str(scope["request_type"])
    return attrs


def _record_direct_metrics(
    base_attrs: Dict[str, Any], outcome: Dict[str, Any], seconds: float,
    input_tokens: Optional[int] = None, output_tokens: Optional[int] = None,
) -> None:
    """Record GenAI histograms for an embedding or direct SDK call without raising."""
    try:
        from core.observability.metrics import record_llm_call

        known = {**base_attrs, **outcome}
        metric_attrs = {key: known[key] for key in _METRIC_ATTRIBUTES if key in known}
        record_llm_call(metric_attrs, seconds, input_tokens, output_tokens)
    except Exception:  # noqa: BLE001 — logged; the call's result stands
        logger.debug("[otel] direct GenAI metrics skipped", exc_info=True)


def _embedding_input_tokens(response: Any) -> Optional[int]:
    """Reported input tokens on an embedding response, if the provider returned them."""
    usage = getattr(response, "usage", None)
    if usage is None:
        return None
    return _safe_token_count(_first_present(usage, "prompt_tokens", "input_tokens", "total_tokens"))


@contextlib.contextmanager
def _embedding_span(manager: Any) -> Iterator[Tuple[Any, Dict[str, Any]]]:
    """``embeddings {model}`` CLIENT span plus duration/usage metrics."""
    attrs = _guarded(_embedding_attributes, manager)
    name = f"{EMBEDDING_OPERATION} {attrs.get('gen_ai.request.model', 'unknown')}"
    started, outcome = time.monotonic(), {}
    try:
        with _error_typed_span(name, _span_kind("CLIENT"), attrs) as span:
            yield span, outcome
    except BaseException as exc:
        outcome["error.type"] = type(exc).__qualname__
        raise
    finally:
        in_tokens = outcome.pop("_input_tokens", None)
        _record_direct_metrics(attrs, outcome, time.monotonic() - started, in_tokens, None)


def _record_embedding_result(span: Any, outcome: Dict[str, Any], result: Any) -> Any:
    try:
        in_tokens = _embedding_input_tokens(result)
        if in_tokens is not None:
            outcome["_input_tokens"] = in_tokens
            if span is not None:
                span.set_attribute("gen_ai.usage.input_tokens", in_tokens)
    except Exception:  # noqa: BLE001 — logged; the embedding stands
        logger.debug("[otel] embedding response attributes skipped", exc_info=True)
    return result


def traced_embedding_call(call: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap an ``EmbeddingManager`` provider call method (async or sync)."""
    if asyncio.iscoroutinefunction(call):
        @functools.wraps(call)
        async def traced(manager: Any, *args: Any, **kwargs: Any) -> Any:
            if not tracing_enabled():
                return await call(manager, *args, **kwargs)
            with _embedding_span(manager) as (span, outcome):
                return _record_embedding_result(span, outcome, await call(manager, *args, **kwargs))
        return traced

    @functools.wraps(call)
    def traced_sync(manager: Any, *args: Any, **kwargs: Any) -> Any:
        if not tracing_enabled():
            return call(manager, *args, **kwargs)
        with _embedding_span(manager) as (span, outcome):
            return _record_embedding_result(span, outcome, call(manager, *args, **kwargs))
    return traced_sync


def _cached_tokens_detail(usage: Any) -> Any:
    """Extract ``prompt_tokens_details.cached_tokens`` from a dict or SDK usage object."""
    details = (usage.get("prompt_tokens_details") if isinstance(usage, dict)
               else getattr(usage, "prompt_tokens_details", None))
    if details is None:
        return None
    return details.get("cached_tokens") if isinstance(details, dict) else getattr(details, "cached_tokens", None)


def _extract_usage_counts(usage: Any) -> Tuple[Optional[int], Optional[int], Optional[int], Optional[int]]:
    """(input, output, cache_read, cache_write) from a dict or OpenAI/Anthropic SDK usage object."""
    in_tok = _safe_token_count(_first_present(usage, "input_tokens", "prompt_tokens"))
    out_tok = _safe_token_count(_first_present(usage, "output_tokens", "completion_tokens"))
    cache_read_raw = _first_present(usage, "cache_read_input_tokens", "cache_read_tokens")
    if cache_read_raw is None:
        cache_read_raw = _cached_tokens_detail(usage)
    cache_read = _safe_token_count(cache_read_raw)
    cache_write = _safe_token_count(_first_present(usage, "cache_creation_input_tokens", "cache_write_tokens"))
    return in_tok, out_tok, cache_read, cache_write


def _extract_finish_reason(response: Any) -> Optional[str]:
    """Finish/stop reason from an OpenAI, Anthropic, or ``LLMResponse`` object."""
    stop = getattr(response, "stop_reason", None)
    if isinstance(stop, str) and stop:
        return stop
    finish = getattr(response, "finish_reason", None)
    if isinstance(finish, str) and finish:
        return finish
    choices = getattr(response, "choices", None)
    first = choices[0] if isinstance(choices, (list, tuple)) and choices else None
    reason = getattr(first, "finish_reason", None)
    return reason if isinstance(reason, str) and reason else None


def _direct_response_attributes(
    response: Any,
) -> Tuple[Dict[str, Any], Optional[int], Optional[int]]:
    """Attributes and token counts from a direct SDK response (never reads text)."""
    attrs: Dict[str, Any] = {}
    in_tok: Optional[int] = None
    out_tok: Optional[int] = None
    resp_model = getattr(response, "model", None)
    if isinstance(resp_model, str) and resp_model:
        attrs["gen_ai.response.model"] = resp_model
    finish_reason = _extract_finish_reason(response)
    if finish_reason:
        attrs["gen_ai.response.finish_reasons"] = [finish_reason]
    usage = getattr(response, "usage", None)
    if usage is not None:
        in_tok, out_tok, cache_read, cache_write = _extract_usage_counts(usage)
        if in_tok is not None:
            attrs["gen_ai.usage.input_tokens"] = in_tok
        if out_tok is not None:
            attrs["gen_ai.usage.output_tokens"] = out_tok
        if cache_read is not None and cache_read > 0:
            attrs["gen_ai.usage.cache_read.input_tokens"] = cache_read
        if cache_write is not None and cache_write > 0:
            attrs["gen_ai.usage.cache_creation.input_tokens"] = cache_write
    return attrs, in_tok, out_tok


def _apply_direct_response(
    span: Any, metric_attrs: Dict[str, Any], response: Any,
) -> Tuple[Optional[int], Optional[int]]:
    """Attach direct SDK response attributes to ``span``; returns ``(in_tokens, out_tokens)``."""
    try:
        resp_attrs, in_tok, out_tok = _direct_response_attributes(response)
        if span is not None and resp_attrs:
            span.set_attributes(resp_attrs)
        if "gen_ai.response.model" in resp_attrs:
            metric_attrs["gen_ai.response.model"] = resp_attrs["gen_ai.response.model"]
        return in_tok, out_tok
    except Exception:  # noqa: BLE001 — logged; the LLM call's result stands
        logger.debug("[otel] direct LLM response attributes skipped", exc_info=True)
        return None, None


@contextlib.contextmanager
def traced_direct_llm_call(
    provider: str, model: str, *, request_type: str, workspace_id: Any = None,
) -> Iterator[Dict[str, Any]]:
    """CLIENT span ``chat {model}`` + metrics for a direct OpenAI/Anthropic SDK call.

    Assign ``outcome["response"] = resp`` inside the ``with`` block to record model,
    finish reason, and token counts (never prompt, completion, or error text).
    """
    outcome: Dict[str, Any] = {}
    if not tracing_enabled():
        yield outcome
        return
    req_model = str(model or "unknown")
    attrs: Dict[str, Any] = {
        "gen_ai.operation.name": OPERATION,
        "gen_ai.provider.name": provider_name(provider),
        "gen_ai.request.model": req_model,
    }
    if request_type:
        attrs[ATTR_REQUEST_TYPE] = str(request_type)
    if workspace_id:
        attrs[ATTR_WORKSPACE_ID] = str(workspace_id)
    started, metric_outcome = time.monotonic(), {}
    in_tok: Optional[int] = None
    out_tok: Optional[int] = None
    try:
        with _error_typed_span(f"{OPERATION} {req_model}", _span_kind("CLIENT"), attrs) as span:
            yield outcome
            if "response" in outcome:
                in_tok, out_tok = _apply_direct_response(span, metric_outcome, outcome["response"])
    except BaseException as exc:
        metric_outcome["error.type"] = type(exc).__qualname__
        raise
    finally:
        _record_direct_metrics(attrs, metric_outcome, time.monotonic() - started, in_tok, out_tok)
