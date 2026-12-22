"""PRD-299 US-202: on a server key's turn, nobody is asked about a call the key's own rules refuse.

A key's call that waits for a person (``key_asks.a_key_must_ask``: one that asks for confirmation, or one on
``WAITS_FOR_A_PERSON``) raises its approval at the confirmation gate, before its handler runs. The handler's
rules for a key (what the call may name, what it may set) would then speak only after a person had said yes:
the person is asked about a call that cannot run, and one of the key's pending asks is spent on it. So such a
call is put to those same rules first, before any gate, and a refusal is the call's answer: no approval is
raised. Each rule is its category's own function; nothing is decided here, and the handler keeps its rule for
the run after the yes.

``RULES`` names the rule of each waiting action: one written here (wave 2), or the ``key_rule`` of the
category's own module (``RULE_HOMES``, wave 3). ``ASKED_BY_ITS_TARGET`` names the waiting actions that need
none: the one thing their call names is looked up when the card is made
(``subject_targets.resolve_targets``), and a target the key may not reach is never asked about. A waiting
action a key is offered is in one or the other (tests/test_prd299_w2_key_pre_ask.py), so one added later
does not skip the check unseen.

A call the rules pass goes on to the gate as before. Every other turn, and every call that does not wait, is
untouched.
"""
from __future__ import annotations

import importlib
import logging
from typing import Any, Awaitable, Callable, Dict, FrozenSet, Mapping, Optional

from starlette.concurrency import run_in_threadpool

logger = logging.getLogger(__name__)

Rule = Callable[[Any, Any, str, Dict[str, Any]], Awaitable[Optional[Dict[str, Any]]]]

DELETE_AGENT, HEARTBEAT = "platform_delete_agent", "platform_configure_agent_heartbeat"
DELETE_PLAYBOOK, SCHEDULE_PLAYBOOK = "platform_delete_playbook", "platform_schedule_playbook"
DELETE_MEMORY, DELETE_DOCUMENT = "platform_delete_memory", "platform_delete_document"
ASKED_BY_ITS_TARGET: FrozenSet[str] = frozenset({DELETE_DOCUMENT})


def _failed(error: str) -> Dict[str, Any]:
    return {"success": False, "error": error}


async def _agents(db: Any, workspace_id: Any, action: str, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    from modules.tools.discovery.agent_key_writes import refusal_on_a_keys_turn

    return await refusal_on_a_keys_turn(db, workspace_id, action, params)


async def _playbooks(db: Any, workspace_id: Any, action: str, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The Playbook rule; and a delete names its Playbook by id, as the executor's own check after the yes
    requires of it (``core.security.playbook_key_targets``)."""
    from core.security.playbook_key_targets import NO_TARGET, SAYS, playbook_number
    from modules.tools.discovery.playbook_key_writes import refused_by_the_keys_rule

    refusal = await run_in_threadpool(refused_by_the_keys_rule, action, db, workspace_id, params)
    if refusal is None and action == DELETE_PLAYBOOK and playbook_number(params.get("playbook_id")) is None:
        return _failed(SAYS[NO_TARGET])
    return refusal


async def _memory(db: Any, workspace_id: Any, action: str, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    from modules.tools.discovery.memory_key_writes import forget_refusal_before_the_ask

    said = await forget_refusal_before_the_ask(workspace_id, params)
    return _failed(said) if said else None


KEY_RULE = "key_rule"
WORKSPACE_VOLUME = "modules.tools.execution.workspace_key_rules"
CODING_SANDBOX = "modules.tools.execution.sandbox_key_rules"
CODE_GRAPH = "modules.tools.discovery.codegraph_key_writes"
BLOG = "modules.tools.discovery.blog_key_writes"
MARKETPLACE = "modules.tools.discovery.marketplace_key_writes"
SKILLS = "modules.tools.discovery.skill_key_writes"
GOVERNANCE = "modules.tools.discovery.governance_key_writes"
SCHEDULING = "modules.tools.discovery.scheduling_key_writes"
ASSIGN_PLUGIN = "platform_assign_plugin_to_agent"
# PRD-299 Wave 3: the module whose ``key_rule(db, workspace_id, action, params)`` is a waiting action's rule
# for a key: None when the call may go on to be asked about, or the refusal that is the call's answer.
RULE_HOMES: Mapping[str, str] = {
    "workspace_exec": WORKSPACE_VOLUME,
    "workspace_get_public_url": WORKSPACE_VOLUME,
    "workspace_git": WORKSPACE_VOLUME,
    "workspace_grep": WORKSPACE_VOLUME,
    "workspace_html_to_png": WORKSPACE_VOLUME,
    "workspace_list_dir": WORKSPACE_VOLUME,
    "workspace_read_file": WORKSPACE_VOLUME,
    "workspace_write_file": WORKSPACE_VOLUME,
    "sandbox_create": CODING_SANDBOX,
    "sandbox_destroy": CODING_SANDBOX,
    "sandbox_exec": CODING_SANDBOX,
    "sandbox_list": CODING_SANDBOX,
    "sandbox_read_artifacts": CODING_SANDBOX,
    "sandbox_sync_repo": CODING_SANDBOX,
    "platform_codegraph_index": CODE_GRAPH,
    "platform_codegraph_reindex": CODE_GRAPH,
    "platform_codegraph_set_auto_reindex": CODE_GRAPH,
    "platform_scan_business_site": "modules.tools.discovery.intake_key_writes",
    "platform_remove_member": "modules.tools.discovery.team_key_writes",
    "platform_generate_cover_image": BLOG,
    "platform_publish_blog_post": BLOG,  # waits only when its call says so (key_waits.py); its rule holds every call
    "platform_update_blog_post": BLOG,  # as above
    "platform_install_marketplace_agent": MARKETPLACE,
    "platform_install_plugin": MARKETPLACE,
    "platform_install_skill": MARKETPLACE,
    "platform_delete_workspace_skill": SKILLS,
    "platform_run_skill_script": SKILLS,
    "platform_create_blueprint": GOVERNANCE,
    "platform_update_blueprint": GOVERNANCE,
    "platform_cancel_scheduled_task": SCHEDULING,
    "platform_schedule_task": SCHEDULING,
    "platform_update_auto_reporting_prefs": "modules.tools.discovery.auto_reporting_key_writes",
    # PRD-299 Wave 4: the waiting actions written so every route has one, each with its category's rule.
    "platform_add_deliverable_to_knowledge": "modules.tools.discovery.deliverable_key_writes",
    "platform_build_knowledge_graph": "modules.tools.discovery.graph_key_writes",
    "platform_codegraph_delete_project": "modules.tools.discovery.codegraph_delete_key_writes",
    "platform_create_site": "modules.tools.discovery.site_key_writes",
    "platform_create_social_plan": "modules.tools.discovery.social_plan_key_writes",
    "platform_delete_dashboard": "modules.tools.discovery.dashboard_key_writes",  # PRD-300
    "platform_delete_deliverable": "modules.tools.discovery.deliverable_key_writes",
    "platform_delete_end_user_memory": "modules.tools.discovery.end_user_key_writes",
    "platform_delete_knowledge_graph": "modules.tools.discovery.graph_key_writes",
    "platform_delete_mission": "modules.tools.discovery.mission_key_deletes",
    "platform_delete_persona": "modules.tools.discovery.persona_key_writes",
    "platform_delete_social_plan": "modules.tools.discovery.social_plan_key_writes",
    "platform_delete_social_post": "modules.tools.discovery.social_post_tool_key_rules",
    "platform_delete_social_topic": "modules.tools.discovery.social_topic_key_writes",
    "platform_delete_task": "modules.tools.discovery.key_ticket_deletes",
    "platform_erase_end_user": "modules.tools.discovery.end_user_key_writes",
    "platform_generate_document": "modules.tools.discovery.document_generate_key_view",
    "platform_import_knowledge_graph": "modules.tools.discovery.graph_key_writes",
    "platform_install_marketplace_playbook": "modules.tools.discovery.playbook_marketplace_key_writes",
    "platform_remove_deliverable_from_knowledge": "modules.tools.discovery.deliverable_key_writes",
    "platform_reprocess_all_documents": "modules.tools.discovery.document_reprocess_all_writes",
    "platform_run_agent_heartbeat": "modules.tools.discovery.heartbeat_key_writes",
    "platform_run_social_plan_research": "modules.tools.discovery.social_plan_key_writes",
    "platform_scrape_intake_pages": "modules.tools.discovery.intake_scrape_key_writes",
    "platform_set_agent_plugins": "modules.tools.discovery.agent_config_key_writes",
    "platform_set_blog_post_status": "modules.tools.discovery.blog_status_key_writes",
    "platform_set_social_plan_status": "modules.tools.discovery.social_plan_key_writes",
    "platform_submit_marketplace_agent": "modules.tools.discovery.marketplace_submit_key_rule",
    "platform_submit_marketplace_playbook": "modules.tools.discovery.playbook_marketplace_key_writes",
    "platform_uninstall_skill": "modules.tools.discovery.skill_uninstall_key_writes",
    "platform_update_scheduled_task_status": "modules.tools.discovery.scheduled_task_status_key_writes",
    "platform_update_site": "modules.tools.discovery.site_key_writes",
    "platform_update_social_plan": "modules.tools.discovery.social_plan_key_writes",
}


def _in_its_home(home: str) -> Rule:
    """The ``key_rule`` of the module ``home`` names, read when a call first needs it."""
    async def rule(db: Any, workspace_id: Any, action: str, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        return await getattr(importlib.import_module(home), KEY_RULE)(db, workspace_id, action, params)
    return rule


RULES: Mapping[str, Rule] = {DELETE_AGENT: _agents, HEARTBEAT: _agents, DELETE_PLAYBOOK: _playbooks,
                             SCHEDULE_PLAYBOOK: _playbooks, DELETE_MEMORY: _memory, ASSIGN_PLUGIN: _agents,
                             **{action: _in_its_home(home) for action, home in RULE_HOMES.items()}}


async def refused_before_the_ask(db: Any, workspace_id: Any, action: str, params: Any) -> Optional[Dict[str, Any]]:
    """On a server key's turn, the refusal of a call that would wait for a person and that its category's own
    rule for a key refuses; None when the call goes on (to the gate, which asks), on every other turn, and
    for a call whose parameters are not an object (the executor reads those)."""
    from core.security.surface import server_key_principal, server_key_turn

    rule = RULES.get(action)
    if rule is None or not server_key_turn() or not isinstance(params, dict):
        return None
    refusal = await rule(db, workspace_id, action, params)
    if refusal is not None:
        logger.info("[key-pre-ask] %s refused %s before anything was asked: %s", server_key_principal(), action,
                    refusal.get("error"))
    return refusal


__all__ = ["ASKED_BY_ITS_TARGET", "KEY_RULE", "RULES", "RULE_HOMES", "refused_before_the_ask"]
