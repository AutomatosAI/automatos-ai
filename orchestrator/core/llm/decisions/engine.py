"""PRD-248 — the decision engine: dials, backend choice, one ``decide()``.

Callers (AutoBrain today, the tool rerank next) never see a provider. They ask
``get_decision_engine().decide(state=..., questions=...)`` and get a
``DecisionResult`` or ``None``; nothing here raises into a chat turn.

The operating dials live in ``system_settings`` category ``decision_engine``
so a PoC flips from Settings → System without a restart; they are read with
defaults (a missing row is "off", never an error) and cached for a short TTL
so a turn costs one settings read, not five.

Shadow rows go to a JSON-lines file (``DECISION_SHADOW_LOG_PATH``) — durable
where container stdout is not, and what ``scripts.eval.decision_shadow.score``
reads.
"""
from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional

from config import config

from .llm_adapter import ADAPTER_MIN_TIMEOUT_S, PROVIDER_LLM, LLMDecisionAdapter
from .questions import DecisionResult, Question
from .typesafe_client import (
    DEFAULT_MODELS,
    PROVIDER_OPENROUTER,
    PROVIDER_TYPESAFE,
    TypeSafeDecisionClient,
)

logger = logging.getLogger(__name__)

SETTINGS_CATEGORY = "decision_engine"

MODE_OFF = "off"
MODE_SHADOW = "shadow"
MODE_LIVE = "live"
MODES = (MODE_OFF, MODE_SHADOW, MODE_LIVE)

PROVIDER_BEDROCK = "bedrock"
# PRD-285 US-202: your own model server. The engine asks its questions as a plain prompt and
# reads a JSON block out of the reply (``llm_adapter``), which any chat model can answer; no
# structured-output feature of the server is needed, so it runs through the LLM manager as
# Bedrock does, on the model ``decision_engine.model`` names.
PROVIDER_OWN_SERVER = "own_server"
PROVIDERS = (PROVIDER_OPENROUTER, PROVIDER_TYPESAFE, PROVIDER_LLM, PROVIDER_BEDROCK, PROVIDER_OWN_SERVER)
# The routes answered through the LLM manager with a named model (``LLMDecisionAdapter``).
MANAGER_PROVIDERS = (PROVIDER_BEDROCK, PROVIDER_OWN_SERVER)

# How the backend for a route answers (``route_kind``).
ROUTE_SYSTEM_LLM = "system_llm"
ROUTE_MANAGER = "manager"
ROUTE_CLIENT = "client"
ROUTE_REFUSED = "refused"

# Stamped on every shadow row, so the rows before and after a change to the questions or
# the state split cleanly when they are scored. Bump it with every such change. Rows
# written before the stamp existed (the 2026-10-06 baseline) have none: read them as 1.
# 2: 2026-10-06 tuning batch (evidence in session_end/report_triage state, the mission's
#    goal for ticket_assign, rosters as names and roles, one Score per candidate).
SEAM_VERSION = 2

DIALS_TTL_SECONDS = 30.0
TIMEOUT_MIN_S = 0.2
TIMEOUT_MAX_S = 30.0


@dataclass(frozen=True)
class Dials:
    """The ``decision_engine`` settings, defaulted. ``model`` empty means the
    route's pinned default."""

    provider: str = PROVIDER_OPENROUTER
    model: str = ""
    timeout_seconds: float = 2.5
    min_confidence: float = 0.7
    classifier_mode: str = MODE_OFF
    tool_rerank_mode: str = MODE_OFF
    # S4: how wide the embedding candidate list is before the rerank, the
    # per-action probability floor, and the minimum kept when nothing clears it.
    rerank_candidates: int = 30
    rerank_min_probability: float = 0.5
    rerank_min_keep: int = 5
    # S5: four more decision points, shadow only — the engine judges beside the
    # platform's own decision and logs it; nothing here ever changes behaviour.
    ticket_assign_mode: str = MODE_OFF
    session_end_mode: str = MODE_OFF
    hold_risk_mode: str = MODE_OFF
    report_triage_mode: str = MODE_OFF

    @property
    def any_on(self) -> bool:
        return any(
            mode != MODE_OFF
            for mode in (
                self.classifier_mode, self.tool_rerank_mode, self.ticket_assign_mode,
                self.session_end_mode, self.hold_risk_mode, self.report_triage_mode,
            )
        )


DEFAULT_DIALS = Dials()

SettingsReader = Callable[[str, str, Optional[str]], Optional[str]]


def _default_reader(category: str, key: str, default: Optional[str]) -> Optional[str]:
    from core.llm.manager import get_system_setting

    return get_system_setting(category, key, default)


def _scope_execution_id() -> Optional[str]:
    """The usage scope's execution id for this task, or None. Never raises."""
    try:
        from core.llm.usage_context import current_usage_scope

        value = current_usage_scope().get("execution_id")
        return str(value) if value else None
    except Exception:  # noqa: BLE001
        return None


def _as_mode(raw: str, default: str) -> str:
    value = (raw or "").strip().lower()
    return value if value in MODES else default


def _as_float(raw: str, default: float, lo: float, hi: float) -> float:
    try:
        return max(lo, min(hi, float(raw)))
    except (TypeError, ValueError):
        return default


def _as_shadow_only(raw: str, name: str) -> str:
    """The S5 hooks have no live mode: ``live`` reads as ``shadow`` with a
    warning, so a mistyped dial can never change behaviour."""
    mode = _as_mode(raw, MODE_OFF)
    if mode == MODE_LIVE:
        logger.warning("[decision] %s has no live mode — running as shadow", name)
        return MODE_SHADOW
    return mode


def route_kind(d: Dials, policy: Any = None) -> str:
    """How the backend for ``d`` answers under ``policy`` (the active install lock, or None):

    - ``ROUTE_SYSTEM_LLM``: the System LLM tier (``llm``);
    - ``ROUTE_MANAGER``: the LLM manager on ``d.provider`` with a named model: Bedrock, your own
      model server, or the lock's own provider;
    - ``ROUTE_REFUSED``: any other route under a lock (the engine idles);
    - ``ROUTE_CLIENT``: the TypeSafe client (``typesafe``, ``openrouter``).

    Under a lock, Bedrock keeps the manager route it had (its model is checked against the lock),
    and your own model server takes it only when the lock is its own.
    """
    if d.provider == PROVIDER_LLM:
        return ROUTE_SYSTEM_LLM
    if policy is None:
        return ROUTE_MANAGER if d.provider in MANAGER_PROVIDERS else ROUTE_CLIENT
    if d.provider == PROVIDER_BEDROCK or policy.allows_provider(d.provider):
        return ROUTE_MANAGER
    return ROUTE_REFUSED


def route_model(d: Dials, policy: Any = None) -> str:
    """The model the route ``d`` sends to: empty on the System LLM route (the tier's own model);
    on a manager route ``decision_engine.model``, else the lock's system model (empty: the engine
    idles); on the TypeSafe client its pinned default when the setting is empty."""
    kind = route_kind(d, policy)
    if kind == ROUTE_SYSTEM_LLM:
        return ""
    if kind == ROUTE_MANAGER:
        return (d.model or "").strip() or (policy.system_model if policy is not None else "")
    return d.model or DEFAULT_MODELS.get(d.provider, "")


# Detached shadow tasks (fire-and-forget on the running loop). asyncio keeps
# only a weak reference to a running task, so they are held here until done.
_SHADOW_TASKS: set = set()


def _run_detached(coro: Any, purpose: str) -> None:
    try:
        asyncio.run(coro)
    except Exception:  # noqa: BLE001 — a shadow never surfaces
        logger.debug("[decision] detached shadow failed for %s", purpose, exc_info=True)


class DecisionEngine:
    def __init__(
        self,
        *,
        settings_reader: Optional[SettingsReader] = None,
        backend_factory: Optional[Callable[[Dials], Any]] = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._read = settings_reader or _default_reader
        self._backend_factory = backend_factory
        self._clock = clock
        self._dials: Optional[Dials] = None
        self._dials_at = 0.0
        self._backend: Any = None
        self._backend_dials: Optional[Dials] = None
        self._lock = threading.Lock()

    # -- dials --------------------------------------------------------------

    def dials(self, force: bool = False) -> Dials:
        now = self._clock()
        with self._lock:
            fresh = self._dials is not None and (now - self._dials_at) < DIALS_TTL_SECONDS
            if fresh and not force:
                return self._dials  # type: ignore[return-value]
        loaded = self._load_dials()
        with self._lock:
            self._dials = loaded
            self._dials_at = now
        return loaded

    def reload(self) -> Dials:
        return self.dials(force=True)

    def _setting(self, key: str, default: str) -> str:
        try:
            value = self._read(SETTINGS_CATEGORY, key, None)
        except Exception:  # noqa: BLE001 — a settings read must never break a turn
            logger.debug("[decision] settings read failed for %s", key, exc_info=True)
            value = None
        if value is None or str(value).strip() == "":
            return default
        return str(value).strip()

    def _load_dials(self) -> Dials:
        d = DEFAULT_DIALS
        provider = self._setting("provider", d.provider).lower()
        if provider not in PROVIDERS:
            logger.warning("[decision] unknown provider %r — using %s", provider, d.provider)
            provider = d.provider
        return Dials(
            provider=provider,
            model=self._setting("model", d.model),
            timeout_seconds=_as_float(
                self._setting("timeout_seconds", str(d.timeout_seconds)),
                d.timeout_seconds, TIMEOUT_MIN_S, TIMEOUT_MAX_S,
            ),
            min_confidence=_as_float(
                self._setting("min_confidence", str(d.min_confidence)), d.min_confidence, 0.0, 1.0
            ),
            classifier_mode=_as_mode(self._setting("classifier_mode", d.classifier_mode), d.classifier_mode),
            tool_rerank_mode=_as_mode(self._setting("tool_rerank_mode", d.tool_rerank_mode), d.tool_rerank_mode),
            rerank_candidates=int(_as_float(
                self._setting("rerank_candidates", str(d.rerank_candidates)), d.rerank_candidates, 5, 120
            )),
            rerank_min_probability=_as_float(
                self._setting("rerank_min_probability", str(d.rerank_min_probability)),
                d.rerank_min_probability, 0.0, 1.0,
            ),
            rerank_min_keep=int(_as_float(
                self._setting("rerank_min_keep", str(d.rerank_min_keep)), d.rerank_min_keep, 0, 40
            )),
            ticket_assign_mode=_as_shadow_only(self._setting("ticket_assign_mode", d.ticket_assign_mode), "ticket_assign_mode"),
            session_end_mode=_as_shadow_only(self._setting("session_end_mode", d.session_end_mode), "session_end_mode"),
            hold_risk_mode=_as_shadow_only(self._setting("hold_risk_mode", d.hold_risk_mode), "hold_risk_mode"),
            report_triage_mode=_as_shadow_only(self._setting("report_triage_mode", d.report_triage_mode), "report_triage_mode"),
        )

    # -- backend ------------------------------------------------------------

    def backend(self, dials: Optional[Dials] = None) -> Any:
        """The backend for the current dials, or None when the route has no key.
        Rebuilt only when the routing dials change (the HTTP client keeps its
        connection pool across turns)."""
        d = dials or self.dials()
        routing = replace(d, classifier_mode=MODE_OFF, tool_rerank_mode=MODE_OFF, min_confidence=0.0)
        with self._lock:
            if self._backend is not None and self._backend_dials == routing:
                return self._backend
        backend = self._build_backend(d)
        with self._lock:
            self._backend = backend
            self._backend_dials = routing
        return backend

    def _build_backend(self, d: Dials) -> Any:
        if self._backend_factory is not None:
            return self._backend_factory(d)
        from core.llm.model_policy_install import check_install_chat_model, current_install_policy

        policy = current_install_policy()
        kind = route_kind(d, policy)
        if kind == ROUTE_SYSTEM_LLM:
            return LLMDecisionAdapter(timeout_s=max(d.timeout_seconds, ADAPTER_MIN_TIMEOUT_S))
        if kind == ROUTE_MANAGER:
            return self._build_manager_adapter(d, policy, check_install_chat_model)
        if kind == ROUTE_REFUSED:
            logger.warning(
                "[decision] route '%s' is disallowed under active install model policy (%s) — engine idle",
                d.provider, policy.provider,
            )
            return None
        client = TypeSafeDecisionClient(
            provider=d.provider,
            model=route_model(d, policy),
            timeout_s=d.timeout_seconds,
        )
        if not client.is_available():
            logger.info("[decision] route %s has no API key — engine idle", d.provider)
            return None
        return client

    @staticmethod
    def _build_manager_adapter(d: Dials, policy: Any, check_chat: Callable[..., Any]) -> Any:
        """The adapter on ``d.provider`` (Bedrock, your own model server, or the lock's provider)
        with its model (``route_model``); None, and the engine idles, with no model or one the
        lock refuses."""
        chosen_model = route_model(d, policy)
        if not chosen_model:
            logger.warning("[decision] route '%s' has no model configured — engine idle", d.provider)
            return None
        if policy is not None:
            allowed, reason = check_chat(policy.provider, chosen_model, policy=policy)
            if not allowed:
                logger.warning("[decision] model '%s' blocked by install policy (%s) — engine idle",
                               chosen_model, reason)
                return None
        return LLMDecisionAdapter(
            timeout_s=max(d.timeout_seconds, ADAPTER_MIN_TIMEOUT_S),
            provider_override=d.provider,
            model_override=chosen_model,
        )

    # -- the call -----------------------------------------------------------

    async def decide(
        self,
        *,
        state: Any,
        questions: Mapping[str, Question],
        workspace_id: Any,
        agent_id: Optional[int] = None,
        purpose: str = "decision",
    ) -> Optional[DecisionResult]:
        """A result, or None. Bounded by the backend's timeout plus a grace
        second; never raises."""
        d = self.dials()
        try:
            backend = self.backend(d)
            if backend is None:
                return None
            return await asyncio.wait_for(
                backend.decide(
                    state=state,
                    questions=questions,
                    workspace_id=workspace_id,
                    agent_id=agent_id,
                    purpose=purpose,
                ),
                timeout=float(getattr(backend, "timeout_s", d.timeout_seconds)) + 1.0,
            )
        except asyncio.TimeoutError:
            logger.warning("[decision] %s exceeded its budget on %s", d.provider, purpose)
            return None
        except Exception as exc:  # noqa: BLE001 — never into a turn
            logger.warning("[decision] %s raised on %s: %s", d.provider, purpose, exc, exc_info=True)
            return None

    # -- fire-and-forget ----------------------------------------------------

    def shadow(self, coro: Any, purpose: str = "shadow") -> bool:
        """Run ``coro`` beside the caller without ever blocking it: as a task on
        the running loop when there is one, else on a daemon thread with its own
        loop (the sync call sites — the matcher, grant creation). Returns True
        when it was scheduled. Never raises."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        try:
            if loop is not None:
                task = loop.create_task(coro)
                _SHADOW_TASKS.add(task)
                task.add_done_callback(_SHADOW_TASKS.discard)
                return True
            threading.Thread(
                target=_run_detached, args=(coro, purpose),
                name=f"decision-shadow-{purpose}", daemon=True,
            ).start()
            return True
        except Exception:  # noqa: BLE001
            logger.debug("[decision] shadow not scheduled for %s", purpose, exc_info=True)
            try:
                coro.close()
            except Exception:  # noqa: BLE001
                pass
            return False

    # -- shadow log ---------------------------------------------------------

    def record_shadow(self, row: Mapping[str, Any]) -> None:
        """Append one JSON line, stamped with ``SEAM_VERSION``; a write failure is
        logged at debug and dropped.

        The usage scope's ``execution_id`` rides along when one is set, so a
        PRD-247 simulation night (``sim:<campaign>:<scenario>:<run>``) can be
        told apart from the operator's own turns when the log is scored."""
        try:
            path = Path(config.DECISION_SHADOW_LOG_PATH)
            path.parent.mkdir(parents=True, exist_ok=True)
            full: Dict[str, Any] = {"ts": round(time.time(), 3), "seam_version": SEAM_VERSION, **dict(row)}
            execution_id = _scope_execution_id()
            if execution_id and not full.get("execution_id"):
                full["execution_id"] = execution_id
            line = json.dumps(full, ensure_ascii=False, default=str)
            with path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        except Exception:  # noqa: BLE001
            logger.debug("[decision] shadow row not written", exc_info=True)


_engine_lock = threading.Lock()
_engine: Optional[DecisionEngine] = None


def get_decision_engine() -> DecisionEngine:
    global _engine
    if _engine is not None:
        return _engine
    with _engine_lock:
        if _engine is None:
            _engine = DecisionEngine()
    return _engine
