"""The workspace's agents as an org chart: ``GET /api/agents/org-chart`` and ``platform_get_agent_org_chart``.

One function, ``org_chart``, read by the route and by the action, so the two answer the same chart:

- the nodes are the workspace's active agents (the workspace's Auto included, so the chart has one root; the
  global Auto CTO left out even when a row of it carries this workspace's id), each with its job title, team,
  model, skill names, tool count, the agent it reports to and how many report to it. An agent with no manager
  is placed under the workspace's system agent;
- the edges are the reporting lines;
- the teams are the Teams table's names, the source ``GET /api/teams`` reads, so the two never disagree.
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Tuple

from sqlalchemy import func, or_
from sqlalchemy.orm import Session

GLOBAL_CTO_SLUG = "auto-cto"
ACTIVE = "active"


def tool_counts(db: Session, agent_ids: List[int]) -> Dict[int, int]:
    """How many apps each agent is given, by agent id (one query)."""
    from core.models.composio_cache import AgentAppAssignment

    rows = (
        db.query(AgentAppAssignment.agent_id, func.count(AgentAppAssignment.id).label("cnt"))
        .filter(AgentAppAssignment.agent_id.in_(agent_ids))
        .group_by(AgentAppAssignment.agent_id)
        .all()
    )
    return {row.agent_id: row.cnt for row in rows}


def _direct_reports(agents: List[Any]) -> Dict[int, int]:
    """How many of ``agents`` report to each agent among them."""
    ids = {agent.id for agent in agents}
    return dict(Counter(agent.reports_to_id for agent in agents
                        if agent.reports_to_id and agent.reports_to_id in ids))


def _node(agent: Any, parent_id: Any, tools: Dict[int, int], reports: Dict[int, int]) -> Dict[str, Any]:
    return {
        "id": agent.id,
        "name": agent.name,
        "job_title": agent.job_title,
        "team": agent.team,
        "status": agent.status or ACTIVE,
        "model": (agent.model_config or {}).get("model_id"),
        "skills": [skill.name for skill in agent.skills] if agent.skills else [],
        "tools_count": tools.get(agent.id, 0),
        "reports_to_id": parent_id,
        "direct_reports_count": reports.get(agent.id, 0),
        "is_system_agent": agent.is_system_agent or False,
    }


def nodes_and_edges(agents: List[Any], tools: Dict[int, int]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """The chart's nodes (one per agent) and edges (the reporting lines); an agent with no manager placed under
    the system agent."""
    reports = _direct_reports(agents)
    system_agent = next((agent for agent in agents if agent.is_system_agent), None)
    nodes: List[Dict[str, Any]] = []
    edges: List[Dict[str, Any]] = []
    for agent in agents:
        parent_id = agent.reports_to_id
        if parent_id is None and system_agent is not None and agent.id != system_agent.id:
            parent_id = system_agent.id
        nodes.append(_node(agent, parent_id, tools, reports))
        if parent_id is not None:
            edges.append({"from": parent_id, "to": agent.id})
    return nodes, edges


def _active_agents(db: Session, workspace_id: Any) -> List[Any]:
    """The workspace's active agents, the global Auto CTO left out. Most workspace agents have no slug, and
    ``slug != 'auto-cto'`` drops a NULL in SQL, so the OR keeps them."""
    from core.models import Agent

    return (
        db.query(Agent)
        .filter(Agent.workspace_id == workspace_id)
        .filter(Agent.status == ACTIVE)
        .filter(or_(Agent.slug.is_(None), Agent.slug != GLOBAL_CTO_SLUG))
        .all()
    )


def org_chart(db: Session, workspace_id: Any) -> Dict[str, Any]:
    """The workspace's org chart: ``{"nodes", "edges", "teams"}`` (see the module)."""
    from core.team_access import list_teams

    agents = _active_agents(db, workspace_id)
    if not agents:
        return {"nodes": [], "edges": [], "teams": []}
    nodes, edges = nodes_and_edges(agents, tool_counts(db, [agent.id for agent in agents]))
    return {"nodes": nodes, "edges": edges, "teams": [team.name for team in list_teams(db, workspace_id)]}


__all__ = ["org_chart", "nodes_and_edges", "tool_counts"]
