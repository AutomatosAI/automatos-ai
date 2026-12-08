"""PRD-268 §6.11.3 — one probe per server item, each reading what the feature itself reads.

* ``core`` — the database answers ``SELECT 1``: ``api.system_health_checks``' own check,
  which has no timeout of its own (the runner bounds it).
* ``model_route`` — the platform's ``orchestrator_llm`` setting resolves to a provider, a
  model and a key: the check-in's own manager (``services.proactive.runner.heartbeat_llm``,
  ``LLMManager(service_name='heartbeat')``, K9) is built. Building it reads settings and
  credentials; it makes no model call.
* ``web_search`` — ``services.web_search.resolve_backend``, the engine ``web_search`` would
  use for this workspace, or none.
* ``push`` — the Expo push path: always on SaaS (the platform's own project); on a local
  install only once its operator agreed (``services.push.consent``, read strictly, so a
  read that fails is not a "no").
* ``embeddings`` — memory and knowledge search can embed: the platform's embedding manager
  (``core.llm.embedding_manager``, knowledge search) and the memory store's own both have a
  real provider, not the degraded stand-in they fall back to with no key (7 Nov 2026: memory
  was silently off on a self-hosted install). Each loads its provider once, so a key added
  after one loaded reads "needs setup" until a restart, as memory itself does. A check-in's
  field memory embeds too. Loading them reads settings and the key store.
* ``questions_channel`` — where Auto's questions (``platform_notify_owner``) go: ready when they
  stay in the app (no outside channel chosen) or the platform their send picks has a connected
  channel in the workspace; needs setup when a chosen channel is not connected
  (``services.readiness.questions_channel``). Reads the workspace's settings and its channels.

Each runs on its own session, opened and closed by the runner. A probe returns what it
found; an error it cannot place escapes to the runner, which logs it and reads the item as
``needs_setup`` with ``unreadable``.
"""
from __future__ import annotations

import logging
from typing import Optional
from urllib.parse import urlparse
from uuid import UUID

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from api.system_health_checks import _database
from config import config
from core import editions
from core.llm.embedding_status import provider_ready
from core.llm.no_key import provider_label
from services import web_search as search
from services.proactive.runner import heartbeat_llm
from services.push import consent
from services.push.expo import EXPO_SEND_URL
from services.readiness import items as i
from services.readiness import questions_channel as questions
from services.readiness.items import NEEDS_SETUP, READY, Finding, Item

logger = logging.getLogger(__name__)

SEARCH_DISABLED = "off"
_SEARCH_DETAILS = {
    search.BACKEND_OPENROUTER: i.SEARCH_OPENROUTER,
    search.BACKEND_COMPOSIO: i.SEARCH_COMPOSIO,
    search.BACKEND_SEARXNG: i.SEARCH_SEARXNG,
}


def _host(url: str) -> Optional[str]:
    """``host:port`` of a URL (never its user or password), or None when it names none."""
    parsed = urlparse(url)
    if not parsed.hostname:
        return None
    return f"{parsed.hostname}:{parsed.port}" if parsed.port else parsed.hostname


def _database_host(db: Session) -> Optional[str]:
    """Where the session's database is: ``host:port`` (a file database has no host)."""
    url = db.get_bind().engine.url
    if not url.host:
        return None
    return f"{url.host}:{url.port}" if url.port else url.host


def core(db: Session, workspace_id: UUID) -> Finding:
    """The server's database answers."""
    try:
        _database(db)()
    except SQLAlchemyError:
        logger.exception("readiness: the database did not answer")
        return Finding(NEEDS_SETUP, i.CORE_DOWN)
    return Finding(READY, i.CORE_READY, where=_database_host(db))


def model_route(db: Session, workspace_id: UUID) -> Finding:
    """Auto's model, as a check-in resolves it: a provider and a model are set, with a key. The
    finding names that provider and model (#1678): a key saved for another provider doesn't run
    it, and "no key" alone didn't say which key."""
    try:
        manager = heartbeat_llm(workspace_id, None)
    except ValueError:
        return Finding(NEEDS_SETUP, i.MODEL_UNSET, fix=i.CHOOSE_MODEL)
    named = _model_named(manager.config)
    if not manager.config.api_key and not getattr(manager.config, "workload_identity", False):
        return Finding(NEEDS_SETUP, i.MODEL_NO_KEY, fix=i.ADD_KEY, where=named)
    return Finding(READY, i.MODEL_READY, where=named)


def _model_named(llm_config) -> str:
    """``Anthropic claude-haiku-5-5``: the provider's label (its slug when the registry has none),
    then the model, in no language's words."""
    return f"{provider_label(getattr(llm_config.provider, 'value', llm_config.provider))} {llm_config.model}"


def web_search(db: Session, workspace_id: UUID) -> Finding:
    """The search engine ``web_search`` would use for this workspace."""
    if (config.WEB_SEARCH_PROVIDER or "").lower() == SEARCH_DISABLED:
        return Finding(NEEDS_SETUP, i.SEARCH_OFF)
    backend = search.resolve_backend(db, workspace_id)
    if backend is None:
        if editions.current().hosted_services_by_setting:
            return Finding(NEEDS_SETUP, i.SEARCH_OFF)
        return Finding(NEEDS_SETUP, i.SEARCH_NONE, fix=i.ADD_KEY)
    where = _host(config.SEARXNG_URL) if backend == search.BACKEND_SEARXNG else None
    return Finding(READY, _SEARCH_DETAILS[backend], where=where)


def push(db: Session, workspace_id: UUID) -> Finding:
    """Notifications can leave for Expo's push service: always on SaaS, on a local install once agreed."""
    if not editions.current().push_needs_consent:
        return Finding(READY, i.PUSH_READY)
    state = consent.consent_state()
    if state.agreed:
        return Finding(READY, i.PUSH_READY, where=_host(EXPO_SEND_URL))
    return Finding(NEEDS_SETUP, i.PUSH_DECLINED if state.answered else i.PUSH_UNANSWERED, fix=i.ANSWER_PUSH)


def can_embed() -> bool:
    """Knowledge search's embedder and the memory store's own both have a provider."""
    from core.llm.embedding_manager import get_embedding_manager  # loaded only when probed
    from modules.memory.unified_memory_service import get_unified_memory_service

    return provider_ready(get_embedding_manager()) and get_unified_memory_service()._durable.embeddings_ready()


def embeddings(db: Session, workspace_id: UUID) -> Finding:
    """Memory and knowledge search can embed: there is an embedding provider with a key."""
    if can_embed():
        return Finding(READY, i.EMBEDDINGS_READY)
    return Finding(NEEDS_SETUP, i.EMBEDDINGS_NONE, fix=i.ADD_KEY)


def questions_channel(db: Session, workspace_id: UUID) -> Finding:
    """Where Auto's questions go (``services.readiness.questions_channel``). No outside channel chosen is a
    working state: the questions stay in the app, ready, with its own sentence. A channel chosen and not
    connected needs setting up; the finding names the platform."""
    platform = questions.question_platform(questions.workspace_settings(db, workspace_id))
    if platform is None:
        return Finding(READY, i.QUESTIONS_IN_APP)
    if not questions.reaches(db, workspace_id, platform):
        return Finding(NEEDS_SETUP, i.QUESTIONS_NOT_CONNECTED, fix=i.CONNECT_CHANNEL, where=platform)
    return Finding(READY, i.QUESTIONS_READY, where=platform)


ITEMS = (
    Item(i.CORE, (i.FOR_BRIEF, i.FOR_VOICE, i.FOR_PUSH, i.FOR_CHECK_IN), core),
    Item(i.MODEL_ROUTE, (i.FOR_BRIEF, i.FOR_CHECK_IN), model_route),
    Item(i.WEB_SEARCH, (i.FOR_VOICE,), web_search),
    Item(i.PUSH, (i.FOR_PUSH,), push),
    Item(i.EMBEDDINGS, (i.FOR_CHECK_IN,), embeddings),
    Item(i.QUESTIONS_CHANNEL, (i.FOR_CHECK_IN,), questions_channel),
)
