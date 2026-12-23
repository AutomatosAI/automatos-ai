"""Can this workspace call this provider, and who pays? One answer (PRD-287 §4.1, R1, R2, R3, R5).

``workspace_provider_access`` answers, for every chat provider in the registry, whether a call by
this workspace would find a key, which lane would serve it, who pays, and when it would not, why.
It follows ``core.llm.key_resolver.resolve_provider_key`` lane by lane, in the resolver's order:

1. under an install lock that names its key (``key_resolver.names_its_key``), only the lock's
   provider, by the lock's key (``key_resolver.locked_key``), whatever the workspace's credits;
2. the workspace's own key: an active row of this workspace whose "use my key" switch is on (R2),
   read only where ``key_resolver.own_keys_readable`` says a workspace's key is read at all. Where the
   edition bills, a key its provider refused stops the provider with ``key_refused`` and no later lane
   counts (PRD-287 D26, ``core.llm.refused_key``); where it does not, a refused row is not usable and the
   install's lanes answer, as the resolver's do;
3. on an edition that bills, the install's lanes count only while the workspace can pay for them
   (R3): the factory's own check (``AgentFactory._platform_unfunded``), for a call that is not
   background work;
4. a provider that is BYO-key only in this edition (``platform_key_allowed``) has no install lane;
5. the install's lanes: the operator workspace's key, the install's stored key (only the install's own
   rows: ``core.llm.install_credentials``), then the install's own (``providers.install_lane``: the env
   key, the install's own model server's address, the pod's role).

It reads key PRESENCE only. Each store is read with one query that selects the ``provider`` or
``name`` column (and, for the workspace's own keys, the state and the name each was saved under, in the
same query), never a key column: nothing is decrypted, and no key value is returned, logged or cached. The install's stored key also needs an ``api_key`` or ``api_token`` field, which only
decrypting shows, so a row of the install's under one of the resolver's names counts: the answer errs
towards "callable" there.

``provider_lanes`` is the same answer before credits; ``services.ai_providers`` builds the list of
providers a workspace's data goes to on it, so that list does not change with a credit balance.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Tuple

from sqlalchemy.orm import Session

from config import config
from core import editions
from core.llm import install_credentials, key_resolver
from core.llm import providers as registry
from core.llm.refused_key import is_refused, refused_key_sentence
from core.models.core import UserApiKey
from core.models.workspaces import Workspace
from services.credits import routing

logger = logging.getLogger(__name__)

# The names the install's stored key is kept under, in the resolver's order (one list, kept where it is read).
CREDENTIAL_NAME_FORMS: Tuple[str, ...] = install_credentials.CREDENTIAL_NAME_FORMS

# Which lane would serve a call (``ProviderAccess.lane``).
LANE_OWN_KEY = "own_key"                         # the workspace's own key, switch on
LANE_INSTALL_LOCK = "install_lock"               # the one key an install lock allows
LANE_OPERATOR_WORKSPACE = "operator_workspace"   # PLATFORM_KEY_WORKSPACE_ID's key
LANE_CREDENTIAL_STORE = "credential_store"       # the install's stored key (install_credentials)
LANE_ENV = registry.INSTALL_LANE_ENV
LANE_INSTALL_SERVER = registry.INSTALL_LANE_OWN_ADDRESS
LANE_WORKLOAD_IDENTITY = registry.INSTALL_LANE_ROLE

# Who pays for a call (``ProviderAccess.pays``, R5). Stable: screens and Auto read them.
PAYS_OWN_KEY = "own_key"          # the workspace's own key: "Your key"
PAYS_CREDITS = "credits"          # an install lane where the edition bills: "Paid with credits"
PAYS_INSTALL_KEY = "install_key"  # an install lane where it does not: "Install's key"
PAYS_FREE = "free"                # a provider that does not bill for calls (NVIDIA's trial): "Free"
PAYS_OWN_SERVER = "own_server"    # the workspace's or the install's own model server: "Your server"

# Why a provider is not callable (``ProviderAccess.reason``). Stable codes, each with its sentence.
REASON_NO_KEY = "no_key"
REASON_NO_CREDITS = "no_credits"
REASON_OWN_KEY_ONLY = "own_key_only"
REASON_LOCKED = "locked"
REASON_KEY_REFUSED = routing.KEY_REFUSED_CODE  # where it bills: the workspace's own key was refused (D26)
REASON_MESSAGES: Dict[str, str] = {
    REASON_NO_KEY: "No key for this provider. Add one in Settings.",
    REASON_NO_CREDITS: "Top up, or add your own key.",
    REASON_OWN_KEY_ONLY: "This provider runs on your own key only. Add one in Settings.",
    REASON_LOCKED: "This install runs only the models its operator chose.",
    # The words with no key to name; an answer that knows the key names it (``ProviderAccess.message``).
    REASON_KEY_REFUSED: "This provider refused your own key. Replace it in Settings, or switch off 'use my "
                        "key' for this provider to run on credits.",
}
# The same reasons where the install keeps keys to itself (``WORKSPACE_KEYS_ALLOWED`` off, PRD-287 D14): a
# workspace cannot save a key there, so no sentence asks it to.
REASON_MESSAGES_KEYS_KEPT_TO_INSTALL: Dict[str, str] = {
    **REASON_MESSAGES,
    REASON_NO_KEY: "No key for this provider. This install's administrator sets the keys.",
    REASON_NO_CREDITS: "Top up to keep going. This install's administrator sets the keys.",
    REASON_OWN_KEY_ONLY: "This provider needs a key of its own, and this install's administrator sets the keys.",
}

# The name the install lock's key lookups log under (``key_resolver.locked_key``'s ``agent_name``).
_CALLER = "provider access"


@dataclass(frozen=True)
class ProviderLanes:
    """Which lanes could serve one provider for one workspace, before credits are counted."""

    own_key: bool = False
    install: Optional[str] = None   # the install lane that would serve it, or None
    locked_out: bool = False        # an install lock allows another provider
    refused_key: Optional[str] = None  # where it bills: the refused own key's saved name ("" if none); no lane


@dataclass(frozen=True)
class ProviderAccess:
    """Can this workspace call ``provider`` now, by which lane, who pays; when not, why (a code)."""

    provider: str
    is_callable: bool
    lane: Optional[str] = None
    pays: Optional[str] = None
    reason: Optional[str] = None
    refused_key: Optional[str] = None  # with ``key_refused``: the name the refused key was saved under

    @property
    def message(self) -> Optional[str]:
        """The reason's sentence, or None while callable (``reason_message``); for ``key_refused`` with the
        key known, the resolver's own sentence, naming the key (``refused_key_sentence``)."""
        if self.reason == REASON_KEY_REFUSED and self.refused_key is not None:
            return refused_key_sentence(self.provider, self.refused_key)
        return reason_message(self.reason) if self.reason else None


def reason_message(reason: str) -> Optional[str]:
    """The sentence for a reason code, worded for whether a workspace may add a key of its own
    (``providers.workspace_keys_allowed``); the codes themselves never change."""
    messages = REASON_MESSAGES if registry.workspace_keys_allowed() else REASON_MESSAGES_KEYS_KEPT_TO_INSTALL
    return messages.get(reason)


# ---------------------------------------------------------------------------
# The answer
# ---------------------------------------------------------------------------


def workspace_provider_access(db: Session, workspace_id: Any) -> Dict[str, ProviderAccess]:
    """Every chat provider in the registry, by slug, as ``workspace_id`` can call it now.

    Raises when a key store cannot be read: an unknown answer is the caller's to word.
    """
    lanes = provider_lanes(db, workspace_id)
    unfunded = install_lanes_unfunded(db, workspace_id)
    billing = editions.current().billing
    return {slug: _access(slug, found, unfunded, billing) for slug, found in lanes.items()}


def callable_providers(db: Session, workspace_id: Any) -> FrozenSet[str]:
    """The slugs ``workspace_provider_access`` answers callable."""
    return frozenset(slug for slug, access in workspace_provider_access(db, workspace_id).items()
                     if access.is_callable)


def provider_lanes(db: Session, workspace_id: Any) -> Dict[str, ProviderLanes]:
    """Every chat provider's lanes for ``workspace_id``, before credits are counted (steps 1, 2, 4, 5)."""
    from core.llm.model_policy_install import current_install_policy

    slugs = registry.chat_slugs()
    policy = current_install_policy()
    if key_resolver.names_its_key(policy):
        return {slug: _locked_lanes(policy, slug) for slug in slugs}
    own = own_key_states(db, workspace_id)
    install = install_lanes(db, slugs)
    return {slug: _unlocked_lanes(slug, own, install) for slug in slugs}


def _unlocked_lanes(slug: str, own: Dict[str, Optional[str]], install: Dict[str, str]) -> ProviderLanes:
    """Its own key when usable; a refused one (where the edition bills) closes every lane; else the install's."""
    refused = own.get(slug)
    if refused is not None:
        return ProviderLanes(refused_key=refused)
    return ProviderLanes(own_key=slug in own, install=install.get(slug))


def install_lanes_unfunded(db: Session, workspace_id: Any) -> bool:
    """True when the workspace's credits cannot pay for a call on the install's keys now (step 3).

    ``AgentFactory._platform_unfunded``'s rule, for a call that is not background work: False with no
    workspace, on an edition that does not bill, on an allowance, or with credits left."""
    if not workspace_id:
        return False
    funding = routing.workspace_funding(db, workspace_id, background=False)
    return funding.funded_by == routing.FUNDED_BY_CREDITS and not routing.can_pay(funding, 1)


def _locked_lanes(policy: Any, slug: str) -> ProviderLanes:
    """Under a lock that names its key: the lock's key for the provider it allows, nothing for any other."""
    if not policy.allows_provider(slug):
        return ProviderLanes(locked_out=True)
    found = key_resolver.carries_calls(key_resolver.locked_key(policy, slug, _CALLER))
    return ProviderLanes(install=LANE_INSTALL_LOCK if found else None)


def _access(slug: str, lanes: ProviderLanes, unfunded: bool, billing: bool) -> ProviderAccess:
    """The answer for one provider: a refused own key stops it (D26); else its own key, then the lock's
    key (which no credit check stops), then an install lane while the workspace can pay for it."""
    if lanes.refused_key is not None:
        return ProviderAccess(provider=slug, is_callable=False, reason=REASON_KEY_REFUSED,
                              refused_key=lanes.refused_key)
    if lanes.own_key:
        return _callable(slug, LANE_OWN_KEY, billing)
    if lanes.install == LANE_INSTALL_LOCK or (lanes.install is not None and not unfunded):
        return _callable(slug, lanes.install, billing)
    return ProviderAccess(provider=slug, is_callable=False, reason=_closed_reason(slug, lanes, unfunded))


def _callable(slug: str, lane: str, billing: bool) -> ProviderAccess:
    return ProviderAccess(provider=slug, is_callable=True, lane=lane, pays=who_pays(slug, lane, billing))


def who_pays(slug: str, lane: str, billing: bool) -> str:
    """Who pays for a call to ``slug`` served by ``lane`` (R5): your server, free, your key, credits
    where the edition bills, else the install's key."""
    spec = registry.get_spec(slug)
    if spec is not None and spec.kind == registry.KIND_OWN:
        return PAYS_OWN_SERVER
    if spec is not None and spec.free:
        return PAYS_FREE
    if lane == LANE_OWN_KEY:
        return PAYS_OWN_KEY
    return PAYS_CREDITS if billing else PAYS_INSTALL_KEY


def _closed_reason(slug: str, lanes: ProviderLanes, unfunded: bool) -> str:
    if lanes.locked_out:
        return REASON_LOCKED
    if lanes.install is not None and unfunded:
        return REASON_NO_CREDITS
    if not registry.platform_key_allowed(slug):
        return REASON_OWN_KEY_ONLY
    return REASON_NO_KEY


# ---------------------------------------------------------------------------
# Presence reads: one query per store
# ---------------------------------------------------------------------------


def own_key_slugs(db: Session, workspace_id: Any) -> FrozenSet[str]:
    """The chat providers whose calls go out on ``workspace_id``'s own key: one held usable with its switch
    on (``own_key_states``). Where the edition bills that counts a key its provider refused: the calls stay
    on the workspace's own lane, and stop there (D26)."""
    return frozenset(own_key_states(db, workspace_id))


def own_key_states(db: Session, workspace_id: Any) -> Dict[str, Optional[str]]:
    """For each chat provider whose own key ``workspace_id`` holds usable with its switch on: None when a call
    would use it, or the name the key was saved under ("" when none) when its provider refused it, which
    only happens where the edition bills (``key_resolver.usable_own_key_clauses``).

    The rows ``key_resolver.own_key_row`` would pick, in its order (``own_key_order``), read in one query
    by their provider, state and name only: never a key column."""
    if not workspace_id or not key_resolver.own_keys_readable():
        return {}
    workspace_uuid = uuid.UUID(str(workspace_id))
    switched_on = key_resolver.switched_on_providers(db.get(Workspace, workspace_uuid))
    if not switched_on:
        return {}
    rows = (
        db.query(UserApiKey.provider, UserApiKey.check_status, UserApiKey.display_name)
        .filter(*key_resolver.usable_own_key_clauses(workspace_uuid), UserApiKey.provider.in_(sorted(switched_on)))
        .order_by(*key_resolver.own_key_order())
        .all()
    )
    return _first_row_states(rows)


def _first_row_states(rows: Iterable[Any]) -> Dict[str, Optional[str]]:
    """The state of the first row of each chat provider, as ``own_key_states`` answers it."""
    chat = set(registry.chat_slugs())
    states: Dict[str, Optional[str]] = {}
    for row in rows:
        if row.provider in chat and row.provider not in states:
            states = {**states, row.provider: (row.display_name or "") if is_refused(row) else None}
    return states


def install_lanes(db: Session, slugs: List[str]) -> Dict[str, str]:
    """For each of ``slugs`` this edition allows an install key for, the install lane that would serve
    it: the operator workspace's key, the credential store's, then ``providers.install_lane``."""
    allowed = [slug for slug in slugs if registry.platform_key_allowed(slug)]
    operator = set(operator_workspace_slugs(db))
    stored = set(credential_store_slugs(db, allowed))
    lanes: Dict[str, str] = {}
    for slug in allowed:
        lane = _install_lane(slug, operator, stored)
        if lane is not None:
            lanes = {**lanes, slug: lane}
    return lanes


def _install_lane(slug: str, operator: set, stored: set) -> Optional[str]:
    if slug in operator:
        return LANE_OPERATOR_WORKSPACE
    if slug in stored:
        return LANE_CREDENTIAL_STORE
    return registry.install_lane(slug)


def operator_workspace_slugs(db: Session) -> List[str]:
    """Chat providers with an active key in the operator workspace (PLATFORM_KEY_WORKSPACE_ID); never
    your own model server (``workspace_keys.get_platform_workspace_key`` never answers for it)."""
    operator_workspace = operator_workspace_id()
    if operator_workspace is None:
        return []
    rows = (
        db.query(UserApiKey.provider)
        .filter(UserApiKey.workspace_id == operator_workspace, UserApiKey.is_active.is_(True))
        .distinct()
        .all()
    )
    return [slug for slug in _chat_slugs_as_stored(row.provider for row in rows) if not _is_own_kind(slug)]


def operator_workspace_id() -> Optional[uuid.UUID]:
    """The operator workspace, or None when unset or not a UUID (the query would abort the transaction)."""
    raw = (config.PLATFORM_KEY_WORKSPACE_ID or "").strip()
    if not raw:
        return None
    try:
        return uuid.UUID(raw)
    except ValueError:
        logger.warning("PLATFORM_KEY_WORKSPACE_ID is not a UUID; the operator workspace's keys are not counted")
        return None


def credential_store_slugs(db: Session, slugs: List[str]) -> List[str]:
    """Those of ``slugs`` the install holds a stored key for; never your own model server
    (``key_resolver._stored_key`` never reads one for it).

    Read as the resolver reads it: only the install's own rows, in the install's workspace or with no
    workspace (``install_credentials.providers_with_install_key``), by presence in one query.
    """
    return install_credentials.providers_with_install_key(db, [slug for slug in slugs if not _is_own_kind(slug)])


def _chat_slugs_as_stored(stored: Iterable[Optional[str]]) -> List[str]:
    """Those stored provider names that are a chat provider's own slug: the resolver asks for a
    provider by its slug, so a row saved under another name is not the row it reads."""
    chat = set(registry.chat_slugs())
    return sorted({name for name in stored if name in chat})


def _is_own_kind(slug: str) -> bool:
    spec = registry.get_spec(slug)
    return spec is not None and spec.kind == registry.KIND_OWN


__all__ = [
    "CREDENTIAL_NAME_FORMS", "LANE_CREDENTIAL_STORE", "LANE_ENV", "LANE_INSTALL_LOCK", "LANE_INSTALL_SERVER",
    "LANE_OPERATOR_WORKSPACE", "LANE_OWN_KEY", "LANE_WORKLOAD_IDENTITY", "PAYS_CREDITS", "PAYS_FREE",
    "PAYS_INSTALL_KEY", "PAYS_OWN_KEY", "PAYS_OWN_SERVER", "REASON_KEY_REFUSED", "REASON_LOCKED", "REASON_MESSAGES",
    "REASON_MESSAGES_KEYS_KEPT_TO_INSTALL", "REASON_NO_CREDITS",
    "REASON_NO_KEY", "REASON_OWN_KEY_ONLY", "ProviderAccess", "ProviderLanes", "callable_providers",
    "credential_store_slugs", "install_lanes", "install_lanes_unfunded", "operator_workspace_id",
    "operator_workspace_slugs", "own_key_slugs", "own_key_states", "provider_lanes", "reason_message", "who_pays",
    "workspace_provider_access",
]
