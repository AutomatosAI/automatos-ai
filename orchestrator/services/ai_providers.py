"""The AI providers a workspace's data goes to (PRD-266 US-017, D23, K11).

The app's one-time AI consent sheet names them, and shows itself again when the
list changes. ``workspace_ai_providers`` answers a new list of ``{id, name}``,
sorted by id with each id once, built from one small function per source:

* (a) **the workspace's own keys** and (b) **the install's keys**: every chat
  provider a call by this workspace would find a key for, by the callable rule's
  lanes before credits (``services.provider_access.provider_lanes``, which follows
  ``core.llm.key_resolver``): its own active key with its ``byok_overrides``
  switch on, or a key of the install's this edition allows (``platform_key_allowed``:
  NVIDIA is the user's own key on saas): the operator workspace's
  (``PLATFORM_KEY_WORKSPACE_ID``), the credential store's under the resolver's four
  names, the config's env key, the install's own model server's address, or the
  pod's own role; under an install lock, the lock's key only;
* (c) **the embeddings provider**: the ``embeddings.provider`` system setting,
  else ``config.EMBEDDING_PROVIDER``, the read ``EmbeddingManager`` makes
  (``disabled`` and ``huggingface_local`` send nothing out);
* (d) **the RAG reranker** (Cohere), which receives the user's query, when
  reranking is on and the reranker has a key;
* (e) **session-mode runtimes** (local edition with ``CLI_RUNTIME_ENABLED``):
  the CLI each session agent of this workspace runs on, named as the analytics
  page names its spend (Claude Code, Codex, GitHub Copilot);
* (f) **Retell**, when this workspace can use Auto Live voice: Auto Live sends
  the user's audio to Retell (Apple 5.1.2(i)).

Ids are the provider registry's slugs (``core/llm/providers.py``, stable),
names its labels. A key-only provider (Cohere has no chat client) is never a
chat route, so (a) and (b) never list it; (c) and (d) can.

It reads key PRESENCE only. It selects the ``provider`` and ``name`` columns,
never a key column; nothing is decrypted, and no key value is returned, logged
or cached. The resolvers the calls themselves use decrypt and log a line per
call, so they are not called here. Each store is read with one query, whatever
the number of providers.

A key store that cannot be read raises. The settings behind (c), (d) and (f)
are read through their runtime readers, which answer their defaults when the
read fails: the list then says what the runtime itself does in that moment
(the embeddings manager falls back to the config, the reranker to no key, the
voice mint refuses).
"""

from __future__ import annotations

import logging
import uuid
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from sqlalchemy.orm import Session

from config import config
from core import editions
from core.cli_presets import USAGE_PROVIDER_LABELS, usage_provider_slug
from core.cli_runtime import is_cli_agent, session_cli
from core.llm import embedding_manager, rerank_manager
from core.llm import providers as registry
from core.models.core import Agent
from core.models.workspaces import Workspace
from modules.voice import live_settings
from services import plan_tiers, provider_access
from services.provider_access import CREDENTIAL_NAME_FORMS

logger = logging.getLogger(__name__)

# (c) Embeddings provider values that send nothing out: the deterministic
# fallback and the model on this machine (EmbeddingManager._load_provider).
EMBEDDINGS_STAY_HERE = frozenset({"disabled", "huggingface_local"})
# Embeddings provider values the registry knows under another slug.
EMBEDDINGS_REGISTRY_SLUGS = {"huggingface_api": "huggingface"}

# (d) The reranker's provider (core/llm/rerank_manager.py calls Cohere's API).
RERANK_PROVIDER_SLUG = "cohere"

# (f) Retell, the voice vendor Auto Live streams the user's audio to.
RETELL_PROVIDER_ID = "retell"
RETELL_PROVIDER_NAME = "Retell AI"
# The capability family a plan switches voice on with (PLAN_TIERS[*]["families"]),
# and the plan a workspace row without one is on (Workspace.plan's default).
VOICE_FAMILY = "voice"
DEFAULT_PLAN = "basic"

ProviderNames = Dict[str, str]
ProviderSource = Callable[[Session, uuid.UUID], ProviderNames]


def workspace_ai_providers(db: Session, workspace_id: Any) -> List[Dict[str, str]]:
    """The AI providers this workspace's data goes to, as a new list of ``{id, name}``.

    Sorted by id, each id once. Raises when a key store cannot be read: the caller
    decides what an unknown list means (GET /api/workspaces/current answers ``null``).
    """
    workspace_uuid = uuid.UUID(str(workspace_id))
    found: ProviderNames = {}
    for source in _SOURCES:
        found = {**found, **source(db, workspace_uuid)}
    return [{"id": provider_id, "name": found[provider_id]} for provider_id in sorted(found)]


def _registry_names(slugs: Iterable[str]) -> ProviderNames:
    """Each slug's registry label, keyed by its canonical slug (an unknown slug names itself)."""
    names: ProviderNames = {}
    for slug in slugs:
        spec = registry.get_spec(slug)
        names = {**names, **({spec.slug: spec.label} if spec else {slug: slug})}
    return names


# ---------------------------------------------------------------------------
# (a) the workspace's own keys and (b) the install's keys
# ---------------------------------------------------------------------------


def _chat_routes(db: Session, workspace_id: uuid.UUID) -> ProviderNames:
    """(a) and (b): every chat provider a call by this workspace would find a key for, by the callable
    rule's lanes before credits (``services.provider_access.provider_lanes``): its own key with its
    switch on, or a lane of the install's this edition allows. A credit balance does not change the list.
    """
    lanes = provider_access.provider_lanes(db, workspace_id)
    return _registry_names(slug for slug, found in lanes.items() if found.own_key or found.install)


# ---------------------------------------------------------------------------
# (c) the embeddings provider, (d) the reranker
# ---------------------------------------------------------------------------


def _embeddings(_db: Session, _workspace_id: uuid.UUID) -> ProviderNames:
    """(c) The embeddings provider, read by the manager's own read (``configured_provider``).

    The ``embeddings.provider`` system setting, else ``config.EMBEDDING_PROVIDER``;
    ``EMBEDDING_PROVIDER=bedrock`` first (PRD-278 US-501), listed as AWS Bedrock.
    Unset, ``disabled`` and ``huggingface_local`` add none; a slug the registry
    knows takes its label, so a provider that is also a chat route appears once.
    """
    provider = embedding_manager.configured_provider()
    if not provider or provider in EMBEDDINGS_STAY_HERE:
        return {}
    return _registry_names([EMBEDDINGS_REGISTRY_SLUGS.get(provider, provider)])


def _reranker(_db: Session, _workspace_id: uuid.UUID) -> ProviderNames:
    """(d) Cohere, when reranking is on (``embeddings.rerank_enabled``) and the reranker has a key
    (presence: ``is_available``)."""
    if not (rerank_manager.reranking_on() and rerank_manager.get_rerank_manager().is_available()):
        return {}
    return _registry_names([RERANK_PROVIDER_SLUG])


# ---------------------------------------------------------------------------
# (e) session-mode runtimes
# ---------------------------------------------------------------------------


def _session_runtimes(db: Session, workspace_id: uuid.UUID) -> ProviderNames:
    """(e) Local edition with session mode on: the CLI every session agent of this workspace runs on.

    Id the CLI's usage slug, name its label (``core/cli_presets``). Every agent of
    the workspace counts, an inactive one too: the CLI host's claim runs it. A
    CLI with no preset adds none: no host runs it, and its text is never shown.
    Nothing on saas, where session mode cannot be switched on.
    """
    if not (editions.current().session_mode and config.CLI_RUNTIME_ENABLED):
        return {}
    rows = db.query(Agent.configuration).filter(Agent.workspace_id == workspace_id).all()
    slugs = {
        usage_provider_slug(session_cli(row.configuration))
        for row in rows
        if is_cli_agent(row.configuration)
    }
    return {slug: USAGE_PROVIDER_LABELS[slug] for slug in sorted(slugs) if slug in USAGE_PROVIDER_LABELS}


# ---------------------------------------------------------------------------
# (f) Retell, for Auto Live voice
# ---------------------------------------------------------------------------


def _retell(db: Session, workspace_id: uuid.UUID) -> ProviderNames:
    """(f) Retell, when this workspace can use Auto Live voice.

    The mint route's own gates, read through the same helpers, minus the monthly
    cap (a capped workspace is still a Retell user this month): the workspace's
    switch, the plan (saas only), the platform switch, and Retell armed. The
    credentials are read last, and only ``armed`` is kept: no key leaves here.
    """
    workspace = db.get(Workspace, workspace_id)
    if workspace is None or not live_settings.parse_workspace_voice_live(workspace.settings).enabled:
        return {}
    if not _plan_allows_voice(workspace.plan):
        return {}
    if not (live_settings.voice_live_enabled() and live_settings.retell_credentials().armed):
        return {}
    return {RETELL_PROVIDER_ID: RETELL_PROVIDER_NAME}


def _plan_allows_voice(plan: Optional[str]) -> bool:
    """D34: on saas the plan's families switch voice on, or it is a known tier that declares none.

    A tier restricts only by declaring families (``enterprise`` declares none);
    an unknown plan resolves to the entry tier, which does. A local install is
    never plan-gated.
    """
    if not editions.current().billing:
        return True
    plan_name = plan or DEFAULT_PLAN
    if bool(plan_tiers.exposure_for_plan(plan_name)["families"].get(VOICE_FAMILY)):
        return True
    tier = plan_tiers.get_tier(plan_name)
    return isinstance(tier, dict) and not isinstance(tier.get("families"), dict)


_SOURCES: Tuple[ProviderSource, ...] = (
    _chat_routes,
    _embeddings,
    _reranker,
    _session_runtimes,
    _retell,
)

__all__ = ["CREDENTIAL_NAME_FORMS", "workspace_ai_providers"]
