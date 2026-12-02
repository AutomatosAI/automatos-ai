"""One answer to "which key pays for this provider's calls" (F244, night 7).

The Analytics credit card looked for a narrower set of keys than the calls use: a
workspace BYOK row, then the env var. Night 7's calls ran on the operator workspace's
key (PLATFORM_KEY_WORKSPACE_ID). So the card said "No OpenRouter API key configured"
beside $22.65 of OpenRouter spend, and the owner never saw the balance run down.

The agent factory and the card now both use this resolver, in the calls' own order:
1. the workspace's BYOK key, when its override is on;
2. the operator workspace's key;
3. the credential store;
4. the config's env key (Bedrock's only with ``BEDROCK_USES_ENVIRONMENT_CREDENTIALS`` on, PRD-287 R7);
   for a provider whose key is optional (your own model server, PRD-285),
   the install's own address with no key, which resolves to the no-key placeholder;
5. the pod's own cloud role, for a provider whose client can sign with it (Bedrock),
   when ``AWS_USE_WORKLOAD_IDENTITY`` is on (PRD-278 US-103). It resolves with no key
   (``api_key`` empty, ``source`` ``workload_identity``): ``carries_calls`` says it can
   still pay for a call. It never answers after the workspace's own key could not be read
   (``OwnKeyLookupFailed``): a workspace's choice is not replaced by the install's identity.

A provider whose calls are never sent elsewhere (your own model server, PRD-285 §5.6) never
resolves from 2-5 after the workspace's own key could not be read: the install's key would send
the call to a server the workspace did not choose.

Under an install model lock (PRD-284) only the lock's provider resolves, to the one key the lock
allows (``_LOCKED_KEYS``): Bedrock's to the install's own role, your own model server's (PRD-285
§5.9) to ``OWN_MODEL_API_KEY`` or the no-key placeholder. A workspace's own key is never read.

A provider that is BYO-key only in this edition never resolves from 2-5 (PRD-236).
``own_keys_only`` (PRD-265) stops at 1: a workspace whose credits can't pay for the
platform's keys runs on its own keys or not at all.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Optional, Union

logger = logging.getLogger(__name__)

# PRD-278 US-103: the call is signed by the pod's own role; there is no key to send.
SOURCE_WORKLOAD_IDENTITY = "workload_identity"
# The workspace setting that switches its own key on, per provider name (``api/user_api_keys`` writes it).
BYOK_OVERRIDES_KEY = "byok_overrides"


@dataclass
class ResolvedKey:
    """Result of API key resolution with source metadata."""
    api_key: str
    source: str  # "byok", "platform_workspace", "platform", "env"
    is_byok: bool
    provider: str = ""
    # #873: a BYOK key's own endpoint (Azure); None keeps the client's own default
    base_url: Optional[str] = None


@dataclass(frozen=True)
class OwnKeyLookupFailed:
    """The workspace's own key could not be read (a database or decrypt error, logged).

    The platform's stored and env keys are still tried, as before; the install's own role
    is not (PRD-278 US-103).
    """
    provider: str


class OwnKeyUnreadable(RuntimeError):
    """The workspace's own key, read for the address saved with it, could not be read, for a provider
    whose calls are never sent elsewhere (your own model server, PRD-285 §5.6): there is no address to
    call, and the install's is not the workspace's choice."""

    def __init__(self, provider: str) -> None:
        super().__init__(f"The workspace's own key for {provider} could not be read")
        self.provider = provider


def resolve_provider_key(db: Any, provider_name: str, *, workspace_id: Any = None,
                         agent_name: str = "", own_keys_only: bool = False) -> Optional[ResolvedKey]:
    """The key that pays for ``provider_name``'s calls in ``workspace_id``, or None."""
    from core.llm.model_policy_install import current_install_policy

    policy = current_install_policy()
    if names_its_key(policy):
        return locked_key(policy, provider_name, agent_name)
    own_key_lookup_failed = False
    if workspace_id:
        byok = _own_key(db, provider_name, workspace_id)
        own_key_lookup_failed = isinstance(byok, OwnKeyLookupFailed)
        if byok is not None and not own_key_lookup_failed:
            return byok
    if own_keys_only:
        return None
    if own_key_lookup_failed and _stays_with_the_workspaces_choice(provider_name, agent_name):
        return None
    from core.llm.providers import platform_key_allowed

    if not platform_key_allowed(provider_name):
        logger.info("No platform key lane for '%s' in this edition (BYO key only) - %s", provider_name, agent_name)
        return None
    platform = _platform_key(provider_name, agent_name)
    if platform is not None:
        return platform
    return _role_key(provider_name, agent_name, own_key_lookup_failed=own_key_lookup_failed)


def _stays_with_the_workspaces_choice(provider_name: str, agent_name: str) -> bool:
    """After the workspace's own key could not be read: is no platform tier allowed to answer?

    True for a provider whose calls are never sent elsewhere (``never_rerouted``: your own model
    server, PRD-285 §5.6). The install's key would send the call to the install's server, not the
    one the workspace chose, so the call fails with the no-key sentence instead. The twin of the
    rule for the install's own role (``_role_key``)."""
    from core.llm.providers import never_rerouted

    if not never_rerouted(provider_name):
        return False
    logger.warning("Not using the install's key for %s (%s): the workspace's own key could not be read",
                   provider_name, agent_name)
    return True


def _own_key_names(provider_name: str) -> tuple:
    """The names the workspace's own key is looked up under: the registry's canonical slug first, the
    one a workspace's key and its switch are saved under (``api/user_api_keys``), then the given name
    when it differs (an alias an agent was stored with, such as ``aws_bedrock``). So the resolver finds
    the key ``services.provider_access`` counts, by slug, whatever name the caller passes (PRD-278
    US-105, PRD-287 R1)."""
    from core.llm.providers import normalize_slug

    slug = normalize_slug(provider_name)
    if not slug or slug == provider_name:
        return (provider_name,)
    return (slug, provider_name)


def _own_key(db: Any, provider_name: str, workspace_id: Any) -> Union[ResolvedKey, OwnKeyLookupFailed, None]:
    """The workspace's own key under any of ``_own_key_names``: the first found wins; when
    none is found and any lookup failed, ``OwnKeyLookupFailed``."""
    failed: Optional[OwnKeyLookupFailed] = None
    for name in _own_key_names(provider_name):
        found = _byok_key(db, name, workspace_id)
        if isinstance(found, ResolvedKey):
            return found
        failed = failed or (found if isinstance(found, OwnKeyLookupFailed) else None)
    return failed


def own_key(db: Any, provider_name: str, workspace_id: Any) -> Optional[ResolvedKey]:
    """The workspace's own key the resolver's first tier would use for ``provider_name``, decrypted,
    or None: none usable (a lock, ``WORKSPACE_KEYS_ALLOWED`` off, its switch off, no active row) or
    unreadable (logged by ``_byok_key``). For a reader of the key's own account (the Analytics credit
    card), so it reads exactly the key a call would."""
    found = _own_key(db, provider_name, workspace_id)
    return found if isinstance(found, ResolvedKey) else None


def _role_key(provider_name: str, agent_name: str, *, own_key_lookup_failed: bool) -> Optional[ResolvedKey]:
    """The install's own role, the last tier (PRD-278 US-103): only for a provider that can
    use it, with ``AWS_USE_WORKLOAD_IDENTITY`` on, and never after the workspace's own key
    could not be read."""
    from core.llm.providers import runs_on_workload_identity

    if not runs_on_workload_identity(provider_name):
        return None
    if own_key_lookup_failed:
        logger.warning("Not using the install's own role for %s (%s): the workspace's own key could not be read",
                       provider_name, agent_name)
        return None
    logger.info("Using the pod's own role for %s for %s (AWS_USE_WORKLOAD_IDENTITY)", provider_name, agent_name)
    return ResolvedKey(api_key="", source=SOURCE_WORKLOAD_IDENTITY, is_byok=False, provider=provider_name)


def is_workload_identity(resolved: Optional[ResolvedKey]) -> bool:
    """Did the resolver answer with the install's own role (PRD-278 US-103)?

    The one signal that lets a Bedrock client use the SDK's default chain: it rides on
    ``LLMConfig.workload_identity`` to ``bedrock_client.runtime_client``.
    """
    return resolved is not None and getattr(resolved, "source", None) == SOURCE_WORKLOAD_IDENTITY


def carries_calls(resolved: Optional[ResolvedKey]) -> bool:
    """Can ``resolved`` pay for a call: a key to send, or the pod's own role (PRD-278 US-103)?"""
    if resolved is None:
        return False
    return bool(resolved.api_key) or is_workload_identity(resolved)


def with_workload_identity(llm_config: Any) -> Any:
    """A settings-tier config for a provider the install's role can sign for (Bedrock), with
    ``AWS_USE_WORKLOAD_IDENTITY`` on. With no key it is marked to run on that role, in the
    install's region (``AWS_REGION``): the settings path's twin of ``_platform_key``'s last
    tier. With a key it keeps the region its credential names, else ``AWS_REGION`` (PRD-278
    US-105, ``providers.workload_identity_region``). Any other config comes back unchanged."""
    from dataclasses import replace

    from core.llm.providers import runs_on_workload_identity, workload_identity_region

    provider = llm_config.provider.value
    if not runs_on_workload_identity(provider):
        return llm_config
    on_role = llm_config.workload_identity or not llm_config.api_key
    return replace(llm_config, workload_identity=on_role,
                   base_url=workload_identity_region(provider, llm_config.base_url, on_role=on_role))


def own_keys_readable() -> bool:
    """Is a workspace's own key read at all on this install? Never under any install model lock
    (PRD-284, PRD-285 §5.9), nor while the install keeps keys to itself (``WORKSPACE_KEYS_ALLOWED`` off,
    PRD-287 D14); a key saved earlier stays saved. ``own_key_row`` and the presence read that says which
    providers a workspace can call (``services.provider_access``) both ask this one rule."""
    from core.llm.model_policy_install import current_install_policy
    from core.llm.providers import workspace_keys_allowed

    return current_install_policy() is None and workspace_keys_allowed()


def switched_on_providers(workspace: Any) -> frozenset:
    """The provider names whose "use my key" switch (``byok_overrides``) is on for ``workspace``: a
    truthy value under the stored name. None, or no overrides, is none."""
    settings = (getattr(workspace, "settings", None) or {}) if workspace is not None else {}
    overrides = settings.get(BYOK_OVERRIDES_KEY)
    if not isinstance(overrides, dict):
        return frozenset()
    return frozenset(str(name) for name, enabled in overrides.items() if enabled)


def usable_own_key_clauses(workspace_id: Any) -> tuple:
    """The filter a workspace's own key row must pass to be used: this workspace's, and active.

    The one place the state of a saved key joins the rule (PRD-287 R4): ``own_key_row`` and the
    presence read (``services.provider_access``) both filter with it."""
    from core.models.core import UserApiKey

    return (UserApiKey.workspace_id == workspace_id, UserApiKey.is_active.is_(True))


def own_key_row(db: Any, provider_name: str, workspace_id: Any) -> Any:
    """The workspace's own active key row for ``provider_name`` when it has switched the override on,
    else None. Never decrypted here; a database error is raised to the caller.

    The row ``_byok_key`` resolves, so whoever asks which address serves a workspace (PRD-285
    ``own_server_models.serving_workspace``) sees the row its calls use.

    Under any install model lock (PRD-284, PRD-285 §5.9) always None, with no lookup: a workspace's own
    key is never read there, whatever was saved before the lock. On every edition a row is otherwise
    used as saved; where the edition guards a workspace's endpoint, a call to the address it carries is
    pinned (``byok_endpoint.endpoint_http_client``), so an address saved earlier on ``local``, private or
    ``http://``, is refused at the call rather than reached (PRD-285 §5.12).
    """
    from core.models.core import UserApiKey
    from core.models.workspaces import Workspace

    if not own_keys_readable():
        logger.info("A workspace's own key for '%s' is not read on this install (a model lock, or "
                    "WORKSPACE_KEYS_ALLOWED off)", provider_name)
        return None
    workspace = db.query(Workspace).get(workspace_id)
    if provider_name not in switched_on_providers(workspace):
        return None
    row = (db.query(UserApiKey)
           .filter(*usable_own_key_clauses(workspace_id), UserApiKey.provider == provider_name)
           .order_by(UserApiKey.last_used_at.desc().nullslast()).first())
    if row is None:
        logger.info("BYOK enabled but no active key for '%s', falling through", provider_name)
    return row


def _byok_key(db: Any, provider_name: str, workspace_id: Any) -> Union[ResolvedKey, OwnKeyLookupFailed, None]:
    """The workspace's own key, when it has switched the override on for this provider;
    ``OwnKeyLookupFailed`` when it could not be read."""
    try:
        from core.credentials.encryption import get_encryption_service

        row = own_key_row(db, provider_name, workspace_id)
        if row is None:
            return None
        logger.info("Resolved BYOK API key for '%s' workspace=%s", provider_name, workspace_id)
        return ResolvedKey(api_key=get_encryption_service().decrypt(row.encrypted_key), source="byok", is_byok=True,
                           provider=provider_name, base_url=getattr(row, "base_url", None) or None)
    except Exception:
        logger.exception("BYOK key lookup failed for %s; trying the platform's keys", provider_name)
        return OwnKeyLookupFailed(provider=provider_name)


def byok_endpoint(provider_name: str, workspace_id: Any) -> Optional[str]:
    """The endpoint saved with the workspace's BYOK key for ``provider_name`` (#873), or None.

    The same row ``resolve_provider_key`` picks, read in a session of its own: an
    ``LLMManager`` built from a key alone asks for it (``byok_endpoint.with_key_endpoint``).

    Raises ``OwnKeyUnreadable`` when the key could not be read for a provider whose calls are never sent
    elsewhere (your own model server, PRD-285 §5.6); for any other provider that is None, as before.
    """
    from core.database.database import SessionLocal

    db = SessionLocal()
    try:
        resolved = _byok_key(db, provider_name, workspace_id)
    finally:
        db.close()
    if isinstance(resolved, OwnKeyLookupFailed) and _stays_with_the_workspaces_choice(provider_name, "its address"):
        raise OwnKeyUnreadable(provider_name)
    return resolved.base_url if isinstance(resolved, ResolvedKey) else None


def _platform_key(provider_name: str, agent_name: str) -> Optional[ResolvedKey]:
    """The operator workspace's key (never for kind ``own``: ``get_platform_workspace_key``), then
    the credential store's (``_stored_key``), then the env's (``env_chat_key``: Bedrock's only with
    ``BEDROCK_USES_ENVIRONMENT_CREDENTIALS`` on, PRD-287 R7)."""
    from core.llm.providers import env_chat_key
    from core.llm.workspace_keys import get_platform_workspace_key

    ws_key = get_platform_workspace_key(provider_name)
    if ws_key:
        logger.info("Resolved platform key from operator workspace store for '%s' (%s)", provider_name, agent_name)
        return ResolvedKey(api_key=ws_key, source="platform_workspace", is_byok=False, provider=provider_name)
    stored = _stored_key(provider_name, agent_name)
    if stored is not None:
        return stored
    key = env_chat_key(provider_name)
    if key:
        logger.info("Using config API key for %s for %s", provider_name, agent_name)
        return ResolvedKey(api_key=key, source="env", is_byok=False, provider=provider_name)
    return _keyless_install_server(provider_name, agent_name)


def _stored_key(provider_name: str, agent_name: str) -> Optional[ResolvedKey]:
    """The credential store's key for ``provider_name``, or None. Never for your own model server
    (kind ``own``, PRD-285 §5.3): the install's key for it is ``OWN_MODEL_API_KEY`` and nothing else."""
    from core.credentials.resolver import get_credential_resolver
    from core.llm.providers import KIND_OWN, get_spec

    spec = get_spec(provider_name)
    if spec is not None and spec.kind == KIND_OWN:
        return None
    resolver = get_credential_resolver()
    for name in (f"development_{provider_name}_api", f"development_{provider_name}", f"{provider_name}_api",
                 provider_name):
        key = _credential(resolver, name)
        if key:
            logger.info("Resolved platform API key from credential '%s' for %s", name, agent_name)
            return ResolvedKey(api_key=key, source="platform", is_byok=False, provider=provider_name)
    return None


def _keyless_install_server(provider_name: str, agent_name: str) -> Optional[ResolvedKey]:
    """PRD-285 §5.3: the install's own server for a provider whose key is optional, when the
    install names its address and no key: it answers with the no-key placeholder. None otherwise."""
    from core.llm.providers import NO_KEY_PLACEHOLDER, get_spec, install_endpoint

    spec = get_spec(provider_name)
    if spec is None or not spec.key_optional or not install_endpoint(provider_name):
        return None
    logger.info("Using the install's own %s with no key for %s", spec.label, agent_name)
    return ResolvedKey(api_key=NO_KEY_PLACEHOLDER, source="env", is_byok=False, provider=provider_name)


def _install_server_key(provider_name: str, agent_name: str) -> Optional[ResolvedKey]:
    """PRD-285 §5.9: under a lock on the install's own model server, the install's key for it
    (``OWN_MODEL_API_KEY``), else the no-key placeholder when the install names the server's address and
    no key (``_keyless_install_server``). Never a workspace's key, the operator workspace's or the
    credential store's: each could send the call to a server the install did not name."""
    from core.llm.providers import env_api_key

    key = env_api_key(provider_name)
    if key:
        logger.info("Using the install's own model server key for %s (install model lock)", agent_name)
        return ResolvedKey(api_key=key, source="env", is_byok=False, provider=provider_name)
    return _keyless_install_server(provider_name, agent_name)


def _bedrock_role_key(provider_name: str, agent_name: str) -> Optional[ResolvedKey]:
    """PRD-284: under a Bedrock lock, the install's own role, and nothing else."""
    return _role_key(provider_name, agent_name, own_key_lookup_failed=False)


# The one key each install lock answers with (``resolve_provider_key``), by the lock's provider, for
# the provider it allows; any other provider resolves to no key.
_LOCKED_KEYS = {
    "bedrock": _bedrock_role_key,
    "own_server": _install_server_key,
}


def names_its_key(policy: Any) -> bool:
    """Is ``policy`` an install lock that answers with one key of its own (``_LOCKED_KEYS``)? Under one,
    ``locked_key`` is the whole answer for every provider."""
    return policy is not None and policy.provider in _LOCKED_KEYS


def locked_key(policy: Any, provider_name: str, agent_name: str = "") -> Optional[ResolvedKey]:
    """Under a lock that names its key (``names_its_key``): the one key it allows for ``provider_name``,
    or None for any provider the lock does not allow. Reads no workspace's key and decrypts nothing."""
    if not policy.allows_provider(provider_name):
        return None
    return _LOCKED_KEYS[policy.provider](provider_name, agent_name)


def _credential(resolver: Any, name: str) -> Optional[str]:
    try:
        return resolver.get_credential_field(name, "api_key") or resolver.get_credential_field(name, "api_token")
    except Exception:  # noqa: BLE001 - a missing credential is the next name's turn, as the factory always did
        return None


__all__ = [
    "BYOK_OVERRIDES_KEY", "SOURCE_WORKLOAD_IDENTITY", "OwnKeyLookupFailed", "OwnKeyUnreadable", "ResolvedKey",
    "byok_endpoint", "carries_calls", "is_workload_identity", "locked_key", "names_its_key", "own_key_row",
    "own_keys_readable", "resolve_provider_key", "switched_on_providers", "usable_own_key_clauses",
    "with_workload_identity",
]
