"""Partner tools: one call, from the model's arguments to the result (PRD-275).

``UnifiedToolExecutor.execute_tool`` routes by name inside a body far over the code-shape
limit, so a partner tool runs on its seam (``runs_partner_tools``, the innermost wrapper):

1. A name shaped ``<pack>_<tool>`` that is not one of the executor's own tools is looked up:
   the workspace has the pack installed for the calling agent, and the agent lists it
   (``resolve``). Any
   other name, and every name while ``PARTNER_TOOLS_ENABLED`` is off, takes the executor's
   own path untouched.
2. The executor's own gates judge the call first: a widget turn's scopes, a lean turn's
   grants, the policy plane.
3. The arguments are checked against the operation before the key is read.
4. The key is read through the credential store, the request is sent (``client``), and the
   answer is cut to the pack's caps (``shape``). A write the partner accepted (a 2xx) is a
   success even when its answer is empty or cannot be read: reported as a failure, it would be
   sent again. A write whose end is not known says so.
5. One audit row is written for the call (``store.record_call``). A call whose row cannot be
   written gives no answer.

The executor's telemetry row is written for every call, as for any tool. The key, the
headers and the query are never logged, returned or recorded.
"""
from __future__ import annotations

import asyncio
import functools
import inspect
import json
import logging
import time
from contextlib import nullcontext
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Awaitable, Callable, Dict, Mapping, Optional

from modules.tools.execution.action_rows import to_a_connected_app
from modules.tools.execution.policy_asks import asks_for, off_the_loop
from modules.tools.partner import client, limits
from modules.tools.partner.answer import refused, succeeded
from modules.tools.partner.offer import granted_packs, module_state_for_pack, partner_tools_enabled
from modules.tools.partner.pack import BODY_KEY, Operation, Tool, is_read_only_tool, split_tool_name
from modules.tools.partner.request import (
    PartnerRefusal,
    auth_headers,
    checked_arguments,
    checked_base_url,
    chosen_operation,
    render_repository_template,
    request_url,
)
from modules.tools.partner.shape import UNEXPECTED_ANSWER, Shaped, shaped
from modules.tools.partner.store import (
    credential_fields,
    github_accepted,
    installed_packs,
    may_use,
    on_own_session,
    record_call,
)

logger = logging.getLogger(__name__)

Execute = Callable[..., Awaitable[Dict[str, Any]]]

# Prefixes the executor routes itself; a pack cannot be named for one (pack.RESERVED_PACK_NAMES).
EXECUTOR_PREFIXES = ("platform_", "workspace_", "composio_", "telemetry_")
OK, AFTER_OK = 200, 300
KEY_REFUSED_STATUSES = (401, 403)
NOT_FOUND_STATUS = 404
TOO_MANY_STATUS = 429

KEY_REFUSED = "partner_key_refused"
NOT_FOUND = "partner_not_found"
RATE_LIMITED = "partner_rate_limited"
HTTP_ERROR = "partner_http_error"
CREDENTIAL_FAILED = "partner_credential_failed"
AUDIT_FAILED = "partner_audit_failed"
FAILED = "partner_tool_failed"
ENTERPRISE_WRITES_DISABLED = "partner_enterprise_writes_disabled"

MAY_HAVE_SUCCEEDED = " The external write may have succeeded — verify state before retrying."
NO_CONTENT_NOTE = "The partner accepted the write and sent no content back."


@dataclass(frozen=True)
class Resolved:
    """A partner tool the calling agent may run, and the credential its pack uses."""

    pack_name: str
    tool: Tool
    name: str
    credential_id: Optional[int]
    auth_driver: Optional[str] = None
    max_concurrency: int = limits.DEFAULT_MAX_CONCURRENCY
    max_calls_per_minute: int = limits.DEFAULT_MAX_CALLS_PER_MINUTE
    is_v2: bool = False


@dataclass(frozen=True)
class Outcome:
    """How a call that reached the key ended: its result, and what the audit row says."""

    result: Dict[str, Any]
    operation: Operation
    status_code: Optional[int] = None
    error_code: Optional[str] = None
    key_read: bool = True  # False: the credential was refused, so nothing was sent or is recorded


def might_be_partner_tool(executor: Any, tool_name: Any) -> bool:
    """``tool_name`` is shaped like a pack's tool and is not a name the executor routes itself."""
    from modules.tools.execution.refused_calls import is_a_tool
    from modules.tools.execution.unified_executor import TOOL_ALIASES
    from services.module_host.built_in.tools import is_built_in_tool

    if split_tool_name(tool_name) is None or tool_name.startswith(EXECUTOR_PREFIXES):
        return False
    if is_built_in_tool(tool_name):
        return False
    return tool_name not in TOOL_ALIASES and not is_a_tool(executor, tool_name)


def _agent_in_workspace(db: Any, workspace_id: Any, agent_id: Any) -> Optional[Any]:
    from core.models import Agent
    from modules.tools.partner.store import same_workspace

    if db is None or agent_id is None or workspace_id is None:
        return None
    agent = db.query(Agent).filter(Agent.id == agent_id).first()
    if agent is None or not same_workspace(getattr(agent, "workspace_id", None), workspace_id):
        return None
    return agent


def resolve(db: Any, workspace_id: Any, agent_id: Any, tool_name: str) -> Optional[Resolved]:
    """The partner tool ``tool_name`` names for this agent.

    - For a module-owned pack (PRD-297 US-202): the module must be present, allowed and on in
      ``workspace_id`` and the agent must work with that module (no per-pack lists required).
    - For a person-installed pack (PRD-275): the workspace must have installed the pack for this
      agent and the agent's configuration must list it."""
    parts = split_tool_name(tool_name)
    if parts is None:
        return None
    pack_name, short_tool = parts
    for installed in installed_packs(db, workspace_id, [pack_name]):
        module_id = getattr(installed, "module_id", None)
        if module_id is not None:
            agent = _agent_in_workspace(db, workspace_id, agent_id)
            state = module_state_for_pack(db, workspace_id, module_id, agent)
            if state is None:
                return None
            read_only_module = bool(state.read_only)
        else:
            if pack_name not in granted_packs(db, agent_id, workspace_id) or not may_use(installed, agent_id):
                return None
            read_only_module = False
        for tool in installed.pack.tools:
            if tool.name == short_tool:
                if read_only_module and not is_read_only_tool(tool):
                    return None
                return Resolved(
                    installed.pack.name,
                    tool,
                    tool_name,
                    installed.credential_id,
                    auth_driver=installed.pack.auth_driver,
                    max_concurrency=installed.pack.max_concurrency,
                    max_calls_per_minute=installed.pack.max_calls_per_minute,
                    is_v2=installed.pack.is_v2,
                )
    return None


def _http_refusal(resolved: Resolved, status_code: int) -> PartnerRefusal:
    if status_code in KEY_REFUSED_STATUSES:
        scope = f" The key may lack the scope '{resolved.tool.scope}'." if resolved.tool.scope else ""
        return PartnerRefusal(KEY_REFUSED, f"The partner refused the key (HTTP {status_code}).{scope}", status_code)
    if status_code == NOT_FOUND_STATUS:
        return PartnerRefusal(NOT_FOUND, "The partner has no such record (HTTP 404).", status_code)
    if status_code == TOO_MANY_STATUS:
        return PartnerRefusal(RATE_LIMITED, "The partner is limiting requests (HTTP 429). Try again later.",
                              status_code)
    return PartnerRefusal(HTTP_ERROR, f"The partner answered HTTP {status_code}.", status_code)


def _is_write(operation: Operation) -> bool:
    return operation.method != "GET"


def _accepted(status_code: Optional[int]) -> bool:
    return status_code is not None and OK <= status_code < AFTER_OK


def _read_answer(operation: Operation, answer: client.Answer) -> Shaped:
    """The kept fields of a 2xx answer, or a refusal when it is not the JSON the operation describes."""
    try:
        body = json.loads(answer.body.decode("utf-8"))
    except ValueError:
        raise PartnerRefusal(UNEXPECTED_ANSWER, "The partner's answer was not JSON.", answer.status_code) from None
    return shaped(body, operation.response)


def _write_with_no_data(resolved: Resolved, operation: Operation, status_code: int, note: str) -> Dict[str, Any]:
    """The result of a write the partner accepted without an answer the model can be given."""
    return succeeded(resolved.pack_name, resolved.name, operation, status_code, Shaped(None), note=note)


def _unread_write(resolved: Resolved, operation: Operation, status_code: int, refusal: PartnerRefusal) -> Dict[str, Any]:
    note = (f"The partner accepted the write (HTTP {status_code}), but its answer could not be read: "
            f"{refusal.message} Look the record up before sending the write again.")
    return _write_with_no_data(resolved, operation, status_code, note)


def _result_of(resolved: Resolved, operation: Operation, answer: client.Answer) -> Dict[str, Any]:
    """The result for the partner's answer; a refusal for anything but a 2xx, and for a read
    whose 2xx is not the JSON the operation describes."""
    if not _accepted(answer.status_code):
        raise _http_refusal(resolved, answer.status_code)
    if _is_write(operation) and not answer.body.strip():
        return _write_with_no_data(resolved, operation, answer.status_code, NO_CONTENT_NOTE)
    try:
        kept = _read_answer(operation, answer)
    except PartnerRefusal as refusal:
        if not _is_write(operation):
            raise
        return _unread_write(resolved, operation, answer.status_code, refusal)
    return succeeded(resolved.pack_name, resolved.name, operation, answer.status_code, kept)


async def _credential(resolved: Resolved, workspace_id: Any) -> Mapping[str, Any]:
    try:
        return await asyncio.to_thread(on_own_session, credential_fields, workspace_id, resolved.credential_id)
    except PartnerRefusal:
        raise
    except Exception:  # noqa: BLE001 — logged; the call fails clearly and nothing is sent
        logger.exception("[partner-tools] the credential of pack %s could not be read", resolved.pack_name)
        raise PartnerRefusal(CREDENTIAL_FAILED, "The pack's credential could not be read.") from None


def _check_enterprise_write_gate(operation: Operation) -> None:
    """PRD-295 D7 / §5.4: block v2 write/destructive ops where the edition disables partner writes."""
    if operation.method == "GET" and operation.effective_risk == "read":
        return
    from core import editions

    if not editions.current().partner_writes:
        raise PartnerRefusal(
            ENTERPRISE_WRITES_DISABLED,
            "Write operations on partner packs are disabled on this install "
            "(ENTERPRISE_PARTNER_WRITES_ENABLED=false).",
            403,
        )


async def _note_github_accepted(resolved: Resolved, workspace_id: Any) -> None:
    """Take an out-of-date ``expired`` mark off the pack's App. The call goes on whether or not this works."""
    if resolved.credential_id is None:
        return
    try:
        await asyncio.to_thread(on_own_session, github_accepted, workspace_id, resolved.credential_id)
    except Exception:  # noqa: BLE001 — the token is good; the next fresh one tries again
        logger.warning("[partner-tools] could not clear the expired mark of pack %s", resolved.pack_name, exc_info=True)


async def _resolve_request_auth(
    resolved: Resolved,
    operation: Operation,
    arguments: Mapping[str, Any],
    credential: Mapping[str, Any],
    workspace_id: Any,
    acting_user_id: Optional[str] = None,
) -> tuple[str, Dict[str, str]]:
    """Resolve ``(base_url, headers)`` for generic_api, http_basic_auth, github_app, or oauth2."""
    driver = resolved.auth_driver
    if driver == "github_app" or ("app_id" in credential and "private_key_pem" in credential):
        from core.credentials.drivers.github_app import GitHubAppError, mint_installation_token

        repo = render_repository_template(operation, arguments)
        try:
            minted = await mint_installation_token(
                app_id=str(credential.get("app_id") or ""),
                private_key_pem=str(credential.get("private_key_pem") or ""),
                installation_id=str(credential.get("installation_id") or ""),
                api_base_url=credential.get("api_base_url"),
                repository=repo,
                permissions=operation.github_permissions or None,
                allowed_repositories=credential.get("allowed_repositories"),
                credential=SimpleNamespace(id=resolved.credential_id) if resolved.credential_id is not None else None,
                workspace_id=workspace_id,
                user_id=acting_user_id,
            )
        except GitHubAppError as exc:
            raise PartnerRefusal(CREDENTIAL_FAILED, str(exc)) from None
        if not minted.cached:
            await _note_github_accepted(resolved, workspace_id)
        headers = {**operation.headers, "Authorization": f"Bearer {minted.token}"}
        return checked_base_url(minted.api_base_url), headers

    if driver == "oauth2_app_connection" or ("token_url" in credential and "access_token" in credential):
        from core.credentials.drivers.oauth2_pkce import OAuth2DriverError, assert_token_access_allowed

        try:
            assert_token_access_allowed(credential, acting_user_id=acting_user_id)
        except OAuth2DriverError as exc:
            raise PartnerRefusal(CREDENTIAL_FAILED, str(exc), 403) from None
        token = str(credential.get("access_token") or "").strip()
        if not token:
            raise PartnerRefusal(CREDENTIAL_FAILED, "The pack's OAuth connection has no active access token.")
        headers = {**operation.headers, "Authorization": f"Bearer {token}"}
        return checked_base_url(credential.get("base_url")), headers

    headers = {**operation.headers, **auth_headers(credential)}
    return checked_base_url(credential.get("base_url")), headers


def _call_slot(resolved: Resolved, workspace_id: Any) -> Any:
    """The pack's place under its caps for one call; a v1 pack declares none."""
    if not resolved.is_v2:
        return nullcontext()
    return limits.pack_call_slot(
        workspace_id,
        resolved.pack_name,
        max_concurrency=resolved.max_concurrency,
        max_calls_per_minute=resolved.max_calls_per_minute,
    )


async def _send(operation: Operation, url: str, headers: Mapping[str, str],
                arguments: Mapping[str, Any]) -> client.Answer:
    body = arguments.get(BODY_KEY) if operation.body is not None else None
    if not _is_write(operation) and body is None:
        return await client.get(url, headers)
    return await client.request(operation.method, url, headers, json_body=body)


def _end_not_known(refusal: PartnerRefusal) -> bool:
    """A request that was sent and ended without the partner saying yes or no: no status came
    back, or a redirect (which a partner may answer once it has done the write)."""
    if refusal.code == client.HOST_REFUSED:
        return False  # the address was refused before the request
    return refusal.status_code is None or refusal.code == client.REDIRECT_REFUSED


def _refused_outcome(resolved: Resolved, operation: Operation, refusal: PartnerRefusal, *, sent: bool) -> Outcome:
    """How a refused call ended. ``sent``: the request had been handed to the client."""
    if _is_write(operation) and sent:
        if _accepted(refusal.status_code):  # the partner did it, but the client could not read its answer
            result = _unread_write(resolved, operation, refusal.status_code, refusal)
            return Outcome(result, operation, refusal.status_code)
        if _end_not_known(refusal):
            refusal = PartnerRefusal(refusal.code, refusal.message + MAY_HAVE_SUCCEEDED, refusal.status_code)
    result = refused(resolved.pack_name, resolved.name, refusal, operation)
    return Outcome(result, operation, refusal.status_code, refusal.code)


async def _call(
    resolved: Resolved,
    operation: Operation,
    arguments: Mapping[str, Any],
    workspace_id: Any,
    acting_user_id: Optional[str] = None,
) -> Outcome:
    """Read the key, send the HTTP request and shape the answer; every way it can end is an Outcome."""
    try:
        credential = await _credential(resolved, workspace_id)
    except PartnerRefusal as refusal:
        result = refused(resolved.pack_name, resolved.name, refusal, operation)
        return Outcome(result, operation, error_code=refusal.code, key_read=False)
    sent = False
    try:
        base_url, headers = await _resolve_request_auth(
            resolved, operation, arguments, credential, workspace_id, acting_user_id=acting_user_id,
        )
        url = request_url(base_url, operation, arguments)
        async with _call_slot(resolved, workspace_id):
            sent = True
            answer = await _send(operation, url, headers, arguments)
        return Outcome(_result_of(resolved, operation, answer), operation, answer.status_code)
    except PartnerRefusal as refusal:
        return _refused_outcome(resolved, operation, refusal, sent=sent)
    except Exception:  # noqa: BLE001 — logged; the call fails clearly and is still recorded
        logger.exception("[partner-tools] %s failed after its key was read", resolved.name)
        suffix = MAY_HAVE_SUCCEEDED if sent and _is_write(operation) else ""
        failure = PartnerRefusal(FAILED, f"The partner tool failed.{suffix}")
        return Outcome(refused(resolved.pack_name, resolved.name, failure, operation), operation, error_code=FAILED)


async def _recorded(resolved: Resolved, outcome: Outcome, started: float, agent_id: Any) -> Dict[str, Any]:
    """The call's result once its audit row is written; a refusal when the row cannot be."""
    duration_ms = int((time.monotonic() - started) * 1000)
    succeeded_call = bool(outcome.result.get("success"))
    if outcome.key_read and resolved.credential_id is not None:
        try:
            await asyncio.to_thread(
                on_own_session, record_call, resolved.credential_id, tool=resolved.name,
                operation=outcome.operation.name, status_code=outcome.status_code, duration_ms=duration_ms,
                success=succeeded_call, agent_id=agent_id, error_code=outcome.error_code)
        except Exception:  # noqa: BLE001 — logged; an unrecorded call's answer is withheld
            logger.exception("[partner-tools] the audit row for %s could not be written", resolved.name)
            suffix = MAY_HAVE_SUCCEEDED if _is_write(outcome.operation) else ""
            unrecorded = PartnerRefusal(AUDIT_FAILED, f"The call could not be recorded, so its answer is withheld.{suffix}")
            return refused(resolved.pack_name, resolved.name, unrecorded, outcome.operation)
    logger.info("[partner-tools] %s %s: status=%s success=%s %dms", resolved.name, outcome.operation.name,
                outcome.status_code, succeeded_call, duration_ms)
    return outcome.result


async def run(
    resolved: Resolved,
    arguments: Mapping[str, Any],
    *,
    workspace_id: Any,
    agent_id: Any,
    acting_user_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Run one call of a partner tool and return its result. Never raises a refusal."""
    started = time.monotonic()
    try:
        operation, own = chosen_operation(resolved.tool, arguments)
        _check_enterprise_write_gate(operation)
        checked = checked_arguments(operation, own)
    except PartnerRefusal as refusal:  # nothing was sent and the key was not read
        return refused(resolved.pack_name, resolved.name, refusal)
    outcome = await _call(resolved, operation, checked, workspace_id, acting_user_id=acting_user_id)
    return await _recorded(resolved, outcome, started, agent_id)


async def _resolved_for(executor: Any, call: Mapping[str, Any]) -> Optional[Resolved]:
    """The partner tool this call names, or None for a call that is the executor's own."""
    tool_name, workspace_id = call.get("tool_name"), call.get("workspace_id")
    if not partner_tools_enabled() or workspace_id is None or not might_be_partner_tool(executor, tool_name):
        return None
    try:
        return await asyncio.to_thread(on_own_session, resolve, workspace_id, call.get("agent_id"), tool_name)
    except Exception:  # noqa: BLE001 — logged; the executor answers as it would for any name it does not have
        logger.exception("[partner-tools] could not look up '%s'; it takes the executor's own path", tool_name)
        return None


def _confirmation_block_if_plane_inactive(action_def: Any, call: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """Fail closed on ``requires_confirmation`` while the policy plane does not ask for this tool (``policy_asks.asks_for``)."""
    if not getattr(action_def, "requires_confirmation", False):
        return None
    caller_ctx = call.get("caller_context") if isinstance(call.get("caller_context"), Mapping) else {}
    if caller_ctx.get("actor_type") == "user_direct":
        return None
    if asks_for(action_def):
        return None
    return {
        "success": False,
        "error_code": "approval_required",
        "requires_approval": True,
        "tool": action_def.name,
        "error": (
            f"Action '{action_def.name}' requires human confirmation before execution "
            "(policy plane is inactive; refusing to run unconfirmed external write)."
        ),
    }


async def _gated_run(executor: Any, resolved: Resolved, call: Mapping[str, Any]) -> Dict[str, Any]:
    """Run the call behind the executor's own gates, and write its telemetry row and trace.
    A partner's answer is not kept as a tool-outcome memory: the partner's records stay the
    partner's, read again each time they are asked for."""
    from core.observability.tracer import fire_tool_trace
    from modules.tools.execution.telemetry import fire_telemetry

    tool_name, agent_id, workspace_id = resolved.name, call.get("agent_id"), call.get("workspace_id")
    parameters = call.get("parameters") if isinstance(call.get("parameters"), dict) else {}
    caller_ctx = call.get("caller_context") if isinstance(call.get("caller_context"), Mapping) else {}
    acting_user = caller_ctx.get("driving_user_id") or caller_ctx.get("user_id")
    trace = call.get("trace_id") or "no-trace"
    started = time.monotonic()
    result: Dict[str, Any] = {"success": False, "error": "The partner tool did not run.", "tool": tool_name}
    try:
        from modules.tools.discovery.action_registry import scoped_action_definition
        from modules.tools.partner.offer import partner_action_definition

        selected_op = None
        try:
            selected_op, _ = chosen_operation(resolved.tool, parameters)
        except PartnerRefusal:
            selected_op = None
        action_def = partner_action_definition(resolved.pack_name, resolved.tool, selected_op)
        to_a_connected_app()
        with scoped_action_definition(action_def):
            blocked = (
                executor._widget_gate(tool_name, parameters, trace)
                or _confirmation_block_if_plane_inactive(action_def, call)
                or await off_the_loop(
                    executor._policy_gate_check, tool_name, parameters, agent_id=agent_id, workspace_id=workspace_id,
                    caller_context=call.get("caller_context"), trace=trace,
                )
            )
        result = blocked if blocked is not None else await run(
            resolved, parameters, workspace_id=workspace_id, agent_id=agent_id,
            acting_user_id=str(acting_user) if acting_user is not None else None,
        )
        return result
    except Exception:  # noqa: BLE001 — logged; the model is told the tool failed, never why in internals
        logger.exception("[partner-tools] %s failed", tool_name)
        result = {"success": False, "error": "The partner tool failed.", "error_code": FAILED, "tool": tool_name}
        return result
    finally:
        duration_ms, ran = int((time.monotonic() - started) * 1000), bool(result.get("success"))
        fire_telemetry(tool_name=tool_name, parameters=parameters, agent_id=agent_id, workspace_id=workspace_id,
                       result=result, execution_time_ms=duration_ms, caller_context=call.get("caller_context"))
        fire_tool_trace(tool_name=tool_name, success=ran, duration_ms=duration_ms, workspace_id=workspace_id,
                        agent_id=agent_id, error=None if ran else result.get("error"))


def runs_partner_tools(execute: Execute) -> Execute:
    """Wrap ``UnifiedToolExecutor.execute_tool``: a call to one of the workspace's partner tools,
    by an agent that lists its pack, runs here; every other call runs as it did."""
    signature = inspect.signature(execute)

    @functools.wraps(execute)
    async def wrapped(self: Any, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        bound = signature.bind(self, *args, **kwargs)
        bound.apply_defaults()
        resolved = await _resolved_for(self, bound.arguments)
        if resolved is None:
            return await execute(self, *args, **kwargs)
        return await _gated_run(self, resolved, bound.arguments)

    return wrapped


__all__ = ["Outcome", "Resolved", "might_be_partner_tool", "resolve", "run", "runs_partner_tools"]
