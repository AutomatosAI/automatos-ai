"""
PRD-64: Semantic Agent Indexer for Tier 2.5 Routing.

Embeds each agent's capabilities (description, tags, tools, persona, skills,
plugins) into a vector and matches incoming queries by cosine similarity.

Reuses the centralized EmbeddingManager (qwen3-embedding-8b, 2048-dim).
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from typing import List, Optional, Tuple

import numpy as np
from sqlalchemy.orm import Session

from core.database.read_release import release_if_read_only
from core.models.core import Agent

logger = logging.getLogger(__name__)

# --- Thresholds ---
SIMILARITY_DIRECT_ROUTE = 0.95   # Only direct-route for near-perfect matches
SIMILARITY_CANDIDATE_MIN = 0.40  # Include in Tier 3 candidate list above this
MAX_LLM_CANDIDATES = 5           # Max agents passed to Tier 3


# ------------------------------------------------------------------
# Text construction
# ------------------------------------------------------------------

def build_agent_semantic_text(agent: Agent, db: Session) -> str:
    """Concatenate all agent capability data into a single text block for embedding.

    Pulls from: name, description, tags, marketplace_category, agent_type,
    persona, skills, connected apps/tools, and assigned plugins.
    """
    parts: List[str] = []

    # Core identity
    parts.append(f"Agent: {agent.name}")
    if agent.description:
        parts.append(f"Description: {agent.description}")
    if agent.agent_type:
        parts.append(f"Type: {agent.agent_type}")
    if agent.marketplace_category:
        parts.append(f"Category: {agent.marketplace_category}")

    # Tags
    tags = agent.tags or []
    if tags:
        parts.append(f"Tags: {', '.join(str(t) for t in tags)}")

    # Persona
    try:
        if agent.persona_id and agent.persona:
            persona = agent.persona
            parts.append(f"Persona: {persona.name}")
            if persona.description:
                parts.append(f"Persona description: {persona.description}")
    except Exception:
        logger.debug("[semantic] Could not load persona for agent %d", agent.id, exc_info=True)

    # Custom persona prompt
    if agent.use_custom_persona and agent.custom_persona_prompt:
        parts.append(f"Custom persona: {agent.custom_persona_prompt[:300]}")

    # Skills
    try:
        if agent.skills:
            skill_parts = []
            for skill in agent.skills:
                desc = f": {skill.description}" if skill.description else ""
                skill_parts.append(f"{skill.name}{desc}")
            parts.append(f"Skills: {'; '.join(skill_parts)}")
    except Exception:
        logger.debug("[semantic] Could not load skills for agent %d", agent.id, exc_info=True)

    # Connected apps (via AgentAppAssignment)
    try:
        from core.models.composio_cache import AgentAppAssignment, ComposioAppCache

        app_assignments = (
            db.query(AgentAppAssignment)
            .filter(
                AgentAppAssignment.agent_id == agent.id,
                AgentAppAssignment.is_active.is_(True),
            )
            .all()
        )
        if app_assignments:
            app_texts = []
            for assignment in app_assignments:
                app_name = assignment.app_name
                # Try to get description from cache
                cached = (
                    db.query(ComposioAppCache)
                    .filter(ComposioAppCache.app_name == app_name)
                    .first()
                )
                desc = ""
                if cached and cached.description:
                    desc = f": {cached.description[:120]}"
                app_texts.append(f"{app_name}{desc}")
            parts.append(f"Connected apps: {'; '.join(app_texts)}")
    except Exception:
        logger.debug("[semantic] Could not load apps for agent %d", agent.id, exc_info=True)

    # Assigned plugins
    try:
        if agent.assigned_plugins:
            from core.models.marketplace_plugins import MarketplacePlugin

            plugin_texts = []
            for ap in agent.assigned_plugins:
                plugin = db.query(MarketplacePlugin).get(ap.plugin_id)
                if plugin:
                    desc = f": {plugin.description[:120]}" if plugin.description else ""
                    plugin_texts.append(f"{plugin.name}{desc}")
            if plugin_texts:
                parts.append(f"Plugins: {'; '.join(plugin_texts)}")
    except Exception:
        logger.debug("[semantic] Could not load plugins for agent %d", agent.id, exc_info=True)

    return "\n".join(parts)


def _get_embedding_model_id() -> str:
    """Return current embedding model identifier for cache-busting.

    When the provider or model changes, the hash changes, forcing
    all agents to be re-embedded with the new model automatically.
    """
    try:
        from core.llm.embedding_manager import get_embedding_manager
        info = get_embedding_manager().get_provider_info()
        return f"{info.get('provider', 'unknown')}:{info.get('model', 'unknown')}"
    except Exception:
        return "unknown"


def compute_text_hash(text: str) -> str:
    """SHA-256 hex digest for change detection.

    Includes the embedding model identifier so that switching providers
    (e.g. from deterministic fallback to OpenRouter) automatically
    invalidates all cached embeddings.
    """
    model_id = _get_embedding_model_id()
    raw = f"{model_id}|{text}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


# ------------------------------------------------------------------
# Embedding
# ------------------------------------------------------------------

def _stale_semantic_text(agent: Agent, db: Session, force: bool) -> Optional[Tuple[int, str, str]]:
    """The agent's id, its semantic text and the text's hash, or None when its stored embedding is current.

    Synchronous database work (the agent's persona, skills, apps and plugins), so the
    async callers run it in a worker thread. When there is something to embed, the read
    transaction ends here: no connection is held while the embedding is made. That expires
    the agent, so its caller uses the id returned, not the agent's own.
    """
    text = build_agent_semantic_text(agent, db)
    text_hash = compute_text_hash(text)  # Includes model ID — auto-invalidates on provider change

    if not force and agent.semantic_text_hash == text_hash and agent.semantic_embedding:
        logger.debug("[semantic] Agent %d text unchanged, skipping embed", agent.id)
        return None
    agent_id = agent.id
    release_if_read_only(db)
    return agent_id, text, text_hash


def _store_embedding(agent: Agent, db: Session, vector: List[float], text_hash: str) -> None:
    """Write the agent's new embedding (synchronous: a commit, so in a worker thread)."""
    agent_id, name = agent.id, agent.name  # read before the commit, which expires them
    agent.semantic_embedding = vector
    agent.semantic_text_hash = text_hash
    db.add(agent)
    db.commit()

    logger.info("[semantic] Embedded agent %d (%s) — %d dims", agent_id, name, len(vector))


async def embed_agent(agent: Agent, db: Session, *, force: bool = False) -> bool:
    """Generate and store semantic embedding for a single agent.

    Returns True if the embedding was (re)generated, False if skipped. Its database
    work runs in worker threads (PRD-262 US-034), so the event loop keeps serving;
    only the embedding call is awaited on the loop. The session is used by one thread
    at a time.
    """
    from core.llm.embedding_manager import get_embedding_manager

    embedding_mgr = get_embedding_manager()

    stale = await asyncio.to_thread(_stale_semantic_text, agent, db, force)
    if stale is None:
        return False
    agent_id, text, text_hash = stale

    try:
        vector = await embedding_mgr.generate_embedding(text)
    except Exception:
        logger.exception("[semantic] Failed to embed agent %d", agent_id)
        return False

    await asyncio.to_thread(_store_embedding, agent, db, vector, text_hash)
    return True


def _active_agents(workspace_id, db: Session) -> List[Agent]:
    return (
        db.query(Agent)
        .filter(Agent.workspace_id == workspace_id, Agent.status == "active")
        .all()
    )


async def embed_workspace_agents(
    workspace_id, db: Session, *, force: bool = False
) -> int:
    """Embed all active agents in a workspace. Returns count of (re)embedded agents.

    The agents are read in a worker thread (PRD-262 US-034), like each agent's own
    database work in :func:`embed_agent`.
    """
    agents = await asyncio.to_thread(_active_agents, workspace_id, db)
    # Embedding one agent expires them all: the ids are read now, while no query is needed for them.
    ids = [agent.id for agent in agents]

    count = 0
    for agent_id, agent in zip(ids, agents):
        try:
            if await embed_agent(agent, db, force=force):
                count += 1
        except Exception:
            logger.exception("[semantic] Error embedding agent %d", agent_id)

    logger.info(
        "[semantic] Workspace %s: embedded %d/%d agents (force=%s)",
        workspace_id, count, len(agents), force,
    )
    return count


# ------------------------------------------------------------------
# Similarity search
# ------------------------------------------------------------------

def cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
    """Compute cosine similarity between two vectors."""
    a = np.array(vec1, dtype=np.float32)
    b = np.array(vec2, dtype=np.float32)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


async def find_similar_agents(
    query: str,
    workspace_id,
    db: Session,
    *,
    min_score: float = SIMILARITY_CANDIDATE_MIN,
) -> List[Tuple[Agent, float]]:
    """Embed the query and return agents ranked by cosine similarity.

    Only returns agents whose score >= *min_score*, sorted descending.
    """
    # Get agents that have embeddings
    agents = (
        db.query(Agent)
        .filter(
            Agent.workspace_id == workspace_id,
            Agent.status == "active",
            Agent.semantic_embedding.isnot(None),
        )
        .all()
    )

    if not agents:
        return []

    from core.llm.embedding_manager import get_embedding_manager

    embedding_mgr = get_embedding_manager()
    try:
        query_vec = await embedding_mgr.generate_embedding(query)
    except Exception:
        logger.exception("[semantic] Failed to embed query")
        return []

    scored: List[Tuple[Agent, float]] = []
    for agent in agents:
        score = cosine_similarity(query_vec, agent.semantic_embedding)
        if score >= min_score:
            scored.append((agent, score))

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored
