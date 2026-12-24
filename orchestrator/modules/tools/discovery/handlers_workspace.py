"""Workspace handlers for PlatformActionExecutor — workspace info, memory stats, connected apps, store memory."""

import asyncio
import logging
from typing import Any, Dict, List, Optional, Tuple
from uuid import UUID

from sqlalchemy.orm import Session

from core.auth.clerk_person import clerk_person_row
from core.composio.pending_connections import CONNECTED, EXPIRED
from core.composio.workspace_apps import AgentsByApp, agents_by_app, needs_connecting
from modules.tools.discovery.memory_off import (
    NOT_SAVED,
    MemoryReadFailed,
    as_read,
    durable_memory_off_answer,
    failed_read_answer,
    memory_is_off,
    memory_off_answer,
    off_when_nothing_is_found,
)
from modules.tools.discovery.memory_key_writes import MEMORY_NOT_SAVED, stores_as_the_key
from modules.tools.discovery.memory_owner import DRIVER, owned_by_the_driver
from modules.tools.discovery.memory_source import defaults_the_source_type
from modules.tools.discovery.memory_write import memory_metadata, memory_params_refusal, owner_turns, rule_answer
from modules.tools.discovery.rule_replaces import retires_what_it_replaces

logger = logging.getLogger(__name__)

# What platform_get_memory_stats answers when the store fails: a fixed sentence; the store's error goes to the log.
MEMORY_STATS_FAILED = "Memory service error: the stats could not be read."

# The most memories platform_get_memory_stats reads for the workspace, and for each agent. A read that comes back
# this long may have left some out, so its count is said as "or more".
MEMORY_STATS_READ_MAX = 200

# platform_list_connected_apps: the apps it lists (the connected ones, as the Tools page lists them,
# PRD-286 R7), and what the answer means. An agent's use of a connected app is gated by
# core/composio/tool_executor.py (assignment, then connection), with the rule in
# core/composio/agent_apps.py; the note says that rule.
LISTED_STATUSES = frozenset({CONNECTED})
CONNECTED_APPS_NOTE = (
    "connected_apps are the apps connected for the whole workspace. needs_connecting are apps that "
    "agents have assigned and switched on but the workspace has not connected, each with the agents "
    "that need it: those agents cannot use it until the owner or an admin connects it on Tools & "
    "Integrations, or you connect it with platform_connect_app (app_name). One with reason 'expired' "
    "was connected and its sign-in has expired: say so and offer platform_connect_app to reconnect it. "
    "assigned_to_agents counts the "
    "agents that have the app assigned and switched on. "
    "An agent with no apps assigned can use every connected app through composio_execute; an agent "
    "with apps assigned can use only the connected apps assigned and switched on for it."
)
CONNECTED_APPS_UNREAD = (
    "Could not read this workspace's connected apps. Tell the owner the connections could not be checked "
    "just now, never that an app is not connected."
)


def _resolve_owner_subject(db: Session, raw_user_id: Any) -> Optional[str]:
    """PRD-206 S1: turn a caller_context user id into the ``user:{users.id}``
    subject tag (the PRD-196 owner identity). The chat path threads the Clerk
    STRING id (never treat it as ``users.id`` — the #513 lesson); an already-
    internal integer id passes through. Unresolvable → None (no owner tag)."""
    if raw_user_id is None:
        return None
    s = str(raw_user_id)
    if s.isdigit():
        return f"user:{int(s)}"
    try:
        row = clerk_person_row(db, s)
    except Exception:
        logger.warning("[PlatformExecutor] owner-subject resolution failed", exc_info=True)
        return None
    return f"user:{row[0]}" if row else None


async def get_workspace_info(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """The workspace's name, plan and counts. On a server key's turn ``document_count`` counts only the
    documents a key can read (``document_counts_key_view``)."""
    from core.models.workspaces import Workspace

    ws = db.query(Workspace).filter(Workspace.id == workspace_id).first()
    if not ws:
        return {"success": False, "error": "Workspace not found"}

    # Count resources
    from core.models import Agent, Document
    from modules.tools.discovery.document_counts_key_view import counted_for_the_turn  # a key counts what it reads
    agent_count = db.query(Agent).filter(Agent.workspace_id == workspace_id).count()
    doc_count = counted_for_the_turn(db.query(Document).filter(Document.workspace_id == workspace_id)).count()

    return {
        "success": True,
        "workspace": {
            "id": str(ws.id),
            "name": ws.name,
            "plan": ws.plan,
            "is_personal": ws.is_personal,
            "agent_count": agent_count,
            "document_count": doc_count,
            "created_at": ws.created_at.isoformat() if ws.created_at else None,
        },
    }


def _read_was_full(stored: List[Dict[str, Any]]) -> bool:
    """Whether a stats read came back as long as it may be, before what the reader may not see is left out."""
    return len(stored) >= MEMORY_STATS_READ_MAX


async def _agent_stats(service: Any, ws_id: str, scanned_agents: List[Tuple[Any, str]],
                       reader: Any) -> List[Dict[str, Any]]:
    """Each scanned agent's count and first samples, of the memories ``reader`` may read; ``more`` when the
    read was full, so the agent may have more than were counted."""
    from services.memory_reader import readable_by_person

    agent_tasks = [
        service.get_all_memories(workspace_id=ws_id, agent_id=agent_id, limit=MEMORY_STATS_READ_MAX)
        for agent_id, _agent_name in scanned_agents
    ]
    agent_results = await asyncio.gather(*agent_tasks) if agent_tasks else []
    agent_stats = []
    for (agent_id, agent_name), agent_mems in zip(scanned_agents, agent_results):
        stored = as_read(agent_mems, f"agent {agent_id}'s memories")
        readable = readable_by_person(stored, reader)
        if readable:
            agent_stats.append({
                "agent_id": agent_id,
                "agent_name": agent_name,
                "memory_count": len(readable),
                "more": _read_was_full(stored),
                "sample": [(m.get("memory") or m.get("content", ""))[:80] for m in readable[:3]],
            })
    return agent_stats


def _count_said(count: int, more: bool) -> str:
    return f"{count} or more" if more else str(count)


def _stats_text(ws_id: str, global_memories: List[Dict[str, Any]], more_global: bool,
                agent_stats: List[Dict[str, Any]]) -> str:
    """The stats as the model reads them: the counts, with the first samples of each."""
    lines = [f"Memory Stats for workspace {ws_id}:\n",
             f"Global memories: {_count_said(len(global_memories), more_global)}"]
    if global_memories:
        lines.append("Sample global memories:")
        for m in global_memories[:5]:
            content = m.get("memory") or m.get("content", "")
            lines.append(f"  - {content[:100]}")
    total_agent = _count_said(sum(a["memory_count"] for a in agent_stats), any(a["more"] for a in agent_stats))
    lines.append(f"\nAgent-specific memories: {total_agent} across {len(agent_stats)} agent(s)")
    for a in agent_stats:
        lines.append(f"  {a['agent_name']}: {_count_said(a['memory_count'], a['more'])} memories")
        for s in a["sample"]:
            lines.append(f"    - {s[:80]}")
    return "\n".join(lines)


@off_when_nothing_is_found("total_memories")  # no embedding provider: memory is off, not empty
async def get_memory_stats(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Get memory stats from Mem0 -- global + per-agent memories. PRD-206 Q7: the counts and the
    samples hold only what the turn's person may read (``services.memory_reader``, the rule
    ``GET /api/memory`` reads by): a memory private to another person is neither counted nor
    sampled, and on a turn nobody drives no private memory is."""
    from modules.memory.unified_memory_service import get_unified_memory_service
    from services.memory_reader import readable_by_person

    try:
        service = get_unified_memory_service()
        if not service.is_durable_configured:
            return durable_memory_off_answer()

        ws_id = str(workspace_id)
        reader = params.get(DRIVER)

        # Fetch global memories
        stored = as_read(await service.get_all_memories(workspace_id=ws_id, limit=MEMORY_STATS_READ_MAX),
                         "the workspace's memories")
        global_memories = readable_by_person(stored, reader)
        more_global = _read_was_full(stored)

        # Also check per-agent memories for workspace agents
        from core.models.core import Agent
        agents = (
            db.query(Agent.id, Agent.name)
            .filter(Agent.workspace_id == workspace_id)
            .all()
        )

        agent_scan_limit = 10
        scanned_agents = agents[:agent_scan_limit]
        agent_stats = await _agent_stats(service, ws_id, scanned_agents, reader)
        partial = len(agents) > agent_scan_limit or more_global or any(a["more"] for a in agent_stats)

        global_count = len(global_memories) if global_memories else 0
        total_agent = sum(a["memory_count"] for a in agent_stats)

        return {
            "success": True,
            "global_memories": global_count,
            "agent_memories": total_agent,
            "total_memories": global_count + total_agent,
            "agent_stats": agent_stats,
            "partial": partial,
            "scanned_agents": len(scanned_agents),
            "total_agents": len(agents),
            "formatted": _stats_text(ws_id, global_memories, more_global, agent_stats),
        }
    except MemoryReadFailed as failed:  # the service logged the store's error; this names the read
        logger.warning("[PlatformExecutor] Memory stats: the store failed the read of %s", failed)
        return await failed_read_answer(service, MEMORY_STATS_FAILED)
    except Exception as e:
        logger.warning(f"[PlatformExecutor] Memory stats failed: {e}", exc_info=True)
        return {"success": False, "error": MEMORY_STATS_FAILED}


def _roll_back(db: Session) -> None:
    """Leave the caller's session usable after a failed read: a failed statement aborts its transaction."""
    try:
        db.rollback()
    except Exception:
        logger.exception("[PlatformExecutor] rollback after a failed connected-apps read failed too")


def _app_name(connection: Dict[str, Any]) -> str:
    return (connection.get("app_name") or "").upper().strip()


def _is_listed(connection: Dict[str, Any]) -> bool:
    """Only a connected app is listed (PRD-286 R7): ``active``, as recorded. A pending row is not
    connected until a listing settles it from Composio's record; nothing here asks Composio."""
    return bool(_app_name(connection)) and (connection.get("status") or "").lower() in LISTED_STATUSES


def _is_expired(connection: Dict[str, Any]) -> bool:
    """A connection whose sign-in ended at the provider (PRD-286 Wave 5): it needs connecting again."""
    return (connection.get("status") or "").lower() == EXPIRED


def _listed_app(connection: Dict[str, Any], agents: AgentsByApp) -> Dict[str, Any]:
    """One connected app, with how many of the workspace's agents have it assigned and switched on."""
    app = _app_name(connection)
    connected_at = connection.get("connected_at")
    return {
        "app_name": app,
        "status": CONNECTED,
        "connected_at": connected_at.isoformat() if connected_at else None,
        "assigned_to_agents": len(agents.get(app, [])),
    }


def _needs_connecting_answer(waiting: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The apps that need connecting, each named with the agents that need it and why
    (``reason``: ``expired``, its sign-in expired; ``agents``, an agent needs it)."""
    return [
        {"app_name": app["app_name"], "display_name": app["display_name"],
         "agents": [agent["name"] for agent in app["agents"]], "reason": app["reason"]}
        for app in waiting
    ]


def _connected_apps_answer(listed: List[Dict[str, Any]], waiting: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "success": True,
        "connected_apps": listed,
        "count": len(listed),
        "connected_count": len(listed),
        "needs_connecting": _needs_connecting_answer(waiting),
        "note": CONNECTED_APPS_NOTE,
    }


async def list_connected_apps(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """The workspace's connected apps, read through ``EntityManager`` as Socials and
    ``composio_execute`` read them, and the apps its agents need that are not connected
    (``needs_connecting``, PRD-286 §4.2), named with those agents. Before, this listed the apps
    assigned to some agent, so an app connected for the workspace but assigned to no agent was
    missing and Auto told the owner it was not connected. A read only: nothing asks Composio and
    nothing is written. Each app says how many agents have it assigned. A failed read rolls the
    session back."""
    from core.composio.entity_manager import EntityManager

    try:
        manager = EntityManager(db)
        entity = manager.get_entity_by_workspace(workspace_id)
        connections = manager.get_entity_connections(entity["id"]) if entity else []
        listed_rows = [c for c in connections if _is_listed(c)]
        agents = agents_by_app(db, workspace_id)
        waiting = needs_connecting(db, workspace_id, connected={_app_name(c) for c in listed_rows}, agents=agents,
                                   expired={_app_name(c) for c in connections if _is_expired(c)})
    except Exception:
        # Never an empty list here: that would read as "nothing is connected".
        logger.exception("[PlatformExecutor] could not read the connected apps of workspace %s", workspace_id)
        _roll_back(db)
        return {"success": False, "error": CONNECTED_APPS_UNREAD}
    return _connected_apps_answer([_listed_app(c, agents) for c in listed_rows], waiting)


@stores_as_the_key  # PRD-299 US-201: a key's write is a bounded text, to the shared tier, as the key's
@defaults_the_source_type  # PRD-256 FX-013: source_type is optional; the turn's driver sets its default
@owned_by_the_driver  # PRD-256 FX-015: no Clerk id (the local edition), the driving person owns it
@retires_what_it_replaces  # P256-FIX-N15-9 (F429): the owner's new rule retires the one it replaces
async def store_memory(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Store a curated fact in the workspace's long-term memory (``memory_write`` checks the
    params and builds the metadata; P256-FIX-N14-4: in the owner's own words, it is their
    standing rule, and the answer says which it is)."""
    content = params.get("content")
    if not content:
        return {"success": False, "error": "Missing required parameter: content"}
    # PRD-206 S1 (Q3 silent-everything): refuse loudly so the model can tell the user.
    refusal = memory_params_refusal(params)
    if refusal:
        return {"success": False, "error": refusal}

    try:
        from modules.memory.unified_memory_service import get_unified_memory_service

        service = get_unified_memory_service()
        if not service.is_durable_configured:
            return durable_memory_off_answer(NOT_SAVED)

        ws_id = str(workspace_id)
        # F189: a model-chosen agent_id filed the memory in THAT agent's namespace,
        # recalled as its own, and a widget agent recalls only its own: injected
        # text could reach public visitors. Memories go to the workspace, as this
        # tool says; nothing files for another agent (the executor strips the key).
        agent_id_int = None
        # ``_user_id`` is server-injected by the executor (strip-then-inject), never caller-supplied.
        # N17-4: the owner and their messages are read once, for the rule check and the answer.
        owner = _resolve_owner_subject(db, params.get("_user_id"))
        said = owner_turns(db, ws_id, params, owner)
        metadata = memory_metadata(db, ws_id, params, owner, said=said)
        result = await service.store_long_term(
            workspace_id=ws_id,
            content=content,
            agent_id=agent_id_int,
            metadata=metadata,
        )

        if result.get("error"):
            if await memory_is_off(service):  # no embedding provider: say memory is off, not a raw error
                return memory_off_answer(NOT_SAVED)
            # F103: the model must not tell the owner "noted" over a lost write.
            return {"success": False, "error": f"Memory NOT saved — {result['error']}. Tell the owner it was not stored."}
        if result.get("skipped"):  # PRD-274 §5.5, F103: a held write saved nothing, so it is never "Stored"
            return {"success": False, "error": f"Memory NOT saved — {result['skipped']}. Tell them it was not stored."}

        user_id = service.namespace(ws_id).resolve(agent_id_int)
        return {
            "success": True,
            "message": f"Stored in memory (user_id={user_id}): '{content[:100]}'",
            "facts_extracted": result.get("facts_extracted", "unknown"),
            **rule_answer(metadata, content, said),
        }
    except Exception as e:
        logger.warning(f"[PlatformExecutor] Memory store failed: {e}", exc_info=True)
        return {"success": False, "error": MEMORY_NOT_SAVED}


@owned_by_the_driver  # PRD-256 FX-015: on the local edition the driving person is the viewer
async def resume_context(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """PRD-206 S3: 'where did we leave off?' from ANY chat.

    The viewer comes from the server-injected ``_user_id`` (strip-then-inject
    — never spoofable); without one (headless caller) the payload carries
    workspace decisions/open loops but no personal threads.
    """
    from modules.memory.resume_context import build_resume_payload, format_resume_for_llm

    owner = _resolve_owner_subject(db, params.get("_user_id"))
    viewer_user_id = int(owner.split(":", 1)[1]) if owner else None

    payload = await build_resume_payload(
        db,
        workspace_id=str(workspace_id),
        viewer_user_id=viewer_user_id,
    )
    return {
        "success": True,
        **payload,
        "formatted": format_resume_for_llm(payload),
    }


async def checkpoint_thread(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """PRD-206 S2: on-demand thread checkpoint ("save where we are").

    Defaults to the CURRENT conversation via the server-injected
    ``_origin_chat_id`` (never spoofable); an explicit ``chat_id`` param may
    target another thread in the same workspace (the checkpoint runner
    enforces the workspace match).
    """
    chat_id = params.get("chat_id") or params.get("_origin_chat_id")
    if not chat_id:
        return {
            "success": False,
            "error": "No conversation to checkpoint — this tool needs a chat context or an explicit chat_id.",
        }

    from modules.memory.thread_checkpoint import run_thread_checkpoint

    result = await run_thread_checkpoint(
        db,
        workspace_id=str(workspace_id),
        chat_id=str(chat_id),
        trigger="on_demand",
        # An explicit "save where we are" should work even on a short thread.
        min_messages=2,
    )
    if not result.get("success"):
        return {"success": False, "error": result.get("error", "checkpoint failed")}
    summary = result.get("summary") or {}
    return {
        "success": True,
        "message": (
            f"Checkpointed '{summary.get('topic') or 'this thread'}' — "
            f"{len(summary.get('decisions') or [])} decision(s), "
            f"{len(summary.get('open_questions') or [])} open loop(s) on record."
        ),
        "topic": summary.get("topic"),
        "next_step": summary.get("next_step"),
        "stored_memories": result.get("stored_memories", 0),
    }


# ---------------------------------------------------------------------------
# PRD-143 S11 — administration surface: workspace + system settings.
# Operator tier by design (the Rev 2 inversion); safety is the fail-closed
# key whitelist, the executor's confirmation gate and the audit trail.
# ---------------------------------------------------------------------------

# The only workspace.settings keys this tool may write. Other slices have
# their own dedicated tools (power_mode, widget config, autonomy,
# auto-reporting) or are deliberately excluded (integrations carries raw
# tokens; orchestrator has its own seeded-agent PUT flow).
OPERATOR_WORKSPACE_SETTINGS_KEYS = (
    "byok_overrides",
    "default_notification_channel",
    "voice_live",  # PRD-207 S4: {enabled, monthly_cap_minutes, retell_voice_id}
)
# What ``default_notification_channel`` may be: the names the tool's description offers.
DEFAULT_NOTIFICATION_CHANNELS = frozenset({"in_app", "webhook", "telegram", "slack"})


async def update_workspace_settings(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Set one whitelisted workspace-settings key. Fail-closed on any other key."""
    key = params.get("key")
    value = params.get("value")

    try:
        if key not in OPERATOR_WORKSPACE_SETTINGS_KEYS:
            return {
                "success": False,
                "error": f"key must be one of {list(OPERATOR_WORKSPACE_SETTINGS_KEYS)}, got {key!r}",
            }

        from core.models.workspaces import Workspace

        ws = db.query(Workspace).filter(Workspace.id == workspace_id).first()
        if ws is None:
            return {"success": False, "error": "Workspace not found"}

        settings = dict(ws.settings or {})

        if key == "byok_overrides":
            # Same semantics as PUT /api/workspaces/current/byok-preferences:
            # merge, provider-whitelisted, booleans only; under an install lock none is switched on.
            from api.workspaces import _ALLOWED_PROVIDERS
            from core.llm.model_policy_install import byok_overrides_refusal, current_install_policy

            if not isinstance(value, dict):
                return {"success": False, "error": "byok_overrides value must be an object of provider -> bool"}
            refused = byok_overrides_refusal({p: on for p, on in value.items() if p in _ALLOWED_PROVIDERS},
                                             current_install_policy())
            if refused:
                return {"success": False, "error": refused}
            overrides = dict(settings.get("byok_overrides", {}))
            ignored = [p for p in value if p not in _ALLOWED_PROVIDERS]
            for provider, enabled in value.items():
                if provider in _ALLOWED_PROVIDERS:
                    overrides[provider] = bool(enabled)
            settings["byok_overrides"] = overrides
            applied: Any = overrides
        elif key == "voice_live":
            # PRD-207 S4: same fail-closed validation as PUT
            # /api/workspaces/current/voice-live — merge, never replace-blind.
            from modules.voice.live_settings import validate_voice_live_update

            try:
                normalized = validate_voice_live_update(value)
            except ValueError as ve:
                return {"success": False, "error": str(ve)}
            merged = dict(settings.get("voice_live", {}))
            merged.update(normalized)
            settings["voice_live"] = merged
            applied = merged
            ignored = []
        else:  # default_notification_channel
            channel = str(value or "").strip().lower()
            if channel not in DEFAULT_NOTIFICATION_CHANNELS:
                return {
                    "success": False,
                    "error": f"default_notification_channel must be one of {sorted(DEFAULT_NOTIFICATION_CHANNELS)}, got {value!r}",
                }
            settings["default_notification_channel"] = channel
            applied = channel
            ignored = []

        ws.settings = settings
        db.commit()
        from services.readiness import service as readiness

        readiness.forget(workspace_id)

        result = {"success": True, "key": key, "value": applied}
        if ignored:
            result["ignored"] = ignored
        return result
    except Exception as exc:
        db.rollback()
        logger.error("[workspace] update_workspace_settings failed: %s", exc, exc_info=True)
        return {"success": False, "error": "The workspace setting could not be saved."}


# platform_update_system_setting: a secret is never emptied through Auto (PRD-293 D32).
SECRET_NOT_EMPTIED = (
    "An empty value does not remove a secret. A system admin removes it in Settings → System Settings."
)


def _shown_value(s, source: str) -> Optional[str]:
    """What the tool says a setting holds: never a secret; the environment's value where the value comes from
    there (PRD-293 §4.6), else the stored one."""
    from core.settings_register import resolver

    if s.is_sensitive:
        return "****"
    if source == resolver.SOURCE_ENVIRONMENT:
        shown = resolver.environment_value(s.category, s.key)
        if shown is not None:
            return shown
    return s.value


def _masked_setting(s) -> Dict[str, Any]:
    from core.settings_register import resolver

    source = resolver.source_of_row(s.category, s.key, getattr(s, "set_at", None))
    return {
        "id": s.id,
        "category": s.category,
        "key": s.key,
        "value": _shown_value(s, source),
        "is_set": bool(s.value),
        "is_sensitive": bool(s.is_sensitive),
        "is_required": bool(s.is_required),
        "description": s.description,
        "source": source,
        "locked": resolver.is_locked(s.category, s.key),
    }


async def list_system_settings(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """List system settings (optionally by category). Sensitive values are
    ALWAYS masked — secrets never reach the LLM context (the REST router
    returns them raw to admin sessions; the tool deliberately does not)."""
    try:
        from core.models.system_settings import SystemSetting
        from services.mobile.edition_change import RESERVED_SETTING_CATEGORIES

        query = db.query(SystemSetting).filter(SystemSetting.category.notin_(RESERVED_SETTING_CATEGORIES))
        category = params.get("category")
        if category:
            query = query.filter(SystemSetting.category == category)

        rows = query.order_by(SystemSetting.category, SystemSetting.key).all()
        settings = [_masked_setting(s) for s in rows]
        return {"success": True, "settings": settings, "count": len(settings)}
    except Exception as exc:
        logger.error("[workspace] list_system_settings failed: %s", exc, exc_info=True)
        return {"success": False, "error": "The system settings could not be read."}


def _restamp_auto_models(db: Session, setting, old_value: Optional[str], old_stamp: Tuple[Any, Any]) -> Dict[str, Any]:
    """A change of the platform default for Auto (orchestrator_llm provider/model)
    moves the Auto rows still on it, as the System Settings API does
    (core/llm/auto_model_sync): ``{"auto_models": counts}``, or nothing for any other
    setting. A failed move puts the setting back (its value, and its ``set_at`` and ``set_by``
    from ``old_stamp``) and raises, so the tool reports it."""
    from core.llm import auto_model_sync

    if not auto_model_sync.changes_platform_default(setting.category, setting.key, old_value, setting.value):
        return {}
    return {"auto_models": auto_model_sync.restamp_after_settings_change(db, [(setting, old_value)], [old_stamp])}


def _driver_pk(params: Dict[str, Any]) -> Optional[int]:
    """The ``users.id`` the executor injected as ``_driving_user_id`` (never the model's), or None."""
    value = params.get("_driving_user_id")
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _webhook_secret_follows(db: Session, setting, old_value: Optional[str], driver_pk: Optional[int]) -> None:
    """With a new voice provider's key just written to ``setting``, the webhook secret takes it too when it is
    empty or holds the old key, as a save from a screen does: the provider signs its webhooks with that key.
    In the save's transaction; nothing for any other setting, or a webhook secret the environment holds."""
    from datetime import datetime

    from core.models.system_settings import SystemSetting, record_set
    from core.settings_register import resolver
    from modules.voice import live_settings
    from modules.voice.arming import webhook_secret_takes_new_key

    category, secret_key = live_settings.VOICE_SETTINGS_CATEGORY, live_settings.KEY_RETELL_WEBHOOK_SECRET
    if (setting.category, setting.key) != (category, live_settings.KEY_RETELL_API_KEY):
        return
    secret = (
        db.query(SystemSetting)
        .filter(SystemSetting.category == category, SystemSetting.key == secret_key)
        .first()
    )
    if secret is None or secret.value == setting.value or resolver.is_locked(category, secret_key):
        return
    if webhook_secret_takes_new_key(secret.value, old_value):
        secret.value = setting.value
        secret.updated_at = datetime.utcnow()
        record_set(secret, driver_pk)


async def update_system_setting(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Update one system setting by category + key (platform-wide — the
    action carries requires_confirmation=True for exactly that reason).

    As a save from a screen does (PRD-293 §4.6), it records when and for whom (``set_at``,
    ``set_by``: the driving person), and a new voice provider's key may move the webhook secret
    (``_webhook_secret_follows``). A secret is never emptied here. A setting the environment holds (the
    install's lock, or one only the environment sets) and a value its check refuses are refused, as the
    routes refuse them."""
    category = params.get("category")
    key = params.get("key")
    value = params.get("value")
    if not category or not key or value is None:
        return {"success": False, "error": "category, key and value are required"}

    try:
        from datetime import datetime

        from core.llm.auto_model_sync import set_stamp
        from core.llm.model_policy_install import check_system_setting_write
        from core.models.system_settings import SystemSetting, record_set
        from core.settings_register import resolver
        from services.mobile.edition_change import RESERVED_SETTING_CATEGORIES

        allowed, reason = check_system_setting_write(str(category), str(key), str(value))
        if not allowed:
            return {"success": False, "error": reason, "status_code": 422}

        setting = None if category in RESERVED_SETTING_CATEGORIES else (
            db.query(SystemSetting)
            .filter(SystemSetting.category == category, SystemSetting.key == key)
            .first()
        )
        if not setting:
            return {"success": False, "error": f"Setting not found: {category}.{key}"}
        if setting.is_sensitive and not str(value).strip():
            return {"success": False, "error": SECRET_NOT_EMPTIED}
        refusal = resolver.write_refusal(str(category), str(key), str(value))
        if refusal is not None:
            return {"success": False, "error": refusal.message, "status_code": refusal.status_code}

        old_value, old_stamp = setting.value, set_stamp(setting)
        setting.value = str(value)
        setting.updated_at = datetime.utcnow()
        record_set(setting, _driver_pk(params))
        _webhook_secret_follows(db, setting, old_value, _driver_pk(params))
        db.commit()
        resolver.forget(str(category))  # the voice key's save may set the webhook secret as well

        logger.info(
            "[workspace] system setting %s.%s updated via platform tool (workspace %s)",
            category, key, workspace_id,
        )
        # The restamp locks and writes every Auto row: off the event loop, as the
        # module's other blocking work runs (the session is not used meanwhile).
        restamped = await asyncio.to_thread(_restamp_auto_models, db, setting, old_value, old_stamp)
        # A change of a prompt's model queues a check of the stored prompts (PRD-294 §4.6); never raises.
        from services.prompt_route_jobs import queue_check_after_settings_write

        await asyncio.to_thread(queue_check_after_settings_write, [(setting, old_value)])
        return {"success": True, "setting": _masked_setting(setting), **restamped}
    except Exception as exc:
        db.rollback()
        _forget_settings()  # a failed restamp puts the setting back
        logger.error("[workspace] update_system_setting failed: %s", exc, exc_info=True)
        return {"success": False, "error": str(exc)}


def _forget_settings() -> None:
    from core.settings_register import resolver

    resolver.forget()
