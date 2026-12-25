"""Partner tools: installed packs, the credential read and the audit row (PRD-275).

An installed pack is one row of ``workspace_tool_config``, the table that already holds a
workspace's configuration for an integration and its link to a credential: ``tool_id`` is
``partner:<pack name>``, ``configuration.pack`` is the pack as it was checked, and
``credential_id`` is one of the workspace's ``generic_api`` credentials (base URL, API key,
how the key is sent). No new table, and no new kind of credential.

The key is read only through ``CredentialStore.get_decrypted_credential``, which refuses an
inactive or expired credential and audits the access; another workspace's credential is "not
found", as a missing one is. A call that read the key then writes one more
``credential_audit_logs`` row, ``partner_call``: the tool, the operation, the partner's
status code and how long the call took.

The manager who installs a pack names the agents that may use it (``configuration.agents``).
An agent is offered a pack's tools only when it lists the pack *and* the install allows it
(``may_use``): editing an agent (``agents:update``, which an editor holds) cannot reach a
partner's records that installing (``workspace:manage``) did not allow.
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Awaitable, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
from uuid import UUID

from modules.tools.partner.pack import PackError, PartnerPack, parse_pack
from modules.tools.partner.request import PartnerRefusal

logger = logging.getLogger(__name__)

TOOL_ID_PREFIX = "partner:"
PACK_KEY = "pack"
AGENTS_KEY = "agents"
MODULE_ID_KEY = "module_id"
WORKFLOWS_KEY = "workflows"
MAX_AGENTS_PER_PACK = 50
CREDENTIAL_TYPE = "generic_api"
SUPPORTED_V2_CREDENTIAL_TYPES = frozenset({
    "generic_api",
    "http_basic_auth",
    "github_app",
    "oauth2_app_connection",
})
SERVICE_NAME = "partner_tools"
AUDIT_ACTION = "partner_call"
NO_CREDENTIAL = "partner_no_credential"
# How long a call waits for the notice that its connection's sign-in has run out to be sent.
NOTICE_SECONDS = 15.0


@dataclass(frozen=True)
class InstalledPack:
    """A pack a workspace has installed, and the credential its calls use."""

    pack: PartnerPack
    credential_id: Optional[int]
    agents: Tuple[int, ...] = ()  # the agents the install allows; none means the pack is offered to no one
    module_id: Optional[str] = None  # PRD-297 US-202: set when brought by a module's partner-pack part
    workflows: bool = False  # PRD-320 US-303: the install lets workflows use the pack's checks


def _uuid(value: Any) -> UUID:
    return value if isinstance(value, UUID) else UUID(str(value))


def same_workspace(left: Any, right: Any) -> bool:
    """Both name the same workspace; False when either is missing or is not an id."""
    try:
        return left is not None and right is not None and _uuid(left) == _uuid(right)
    except ValueError:
        return False


def _agent_ids(raw: Any) -> Tuple[int, ...]:
    """The agent ids an installed pack allows; anything that is not an id is no agent."""
    if not isinstance(raw, (list, tuple)):
        return ()
    return tuple(sorted({value for value in raw if isinstance(value, int) and not isinstance(value, bool)}))


def may_use(installed: InstalledPack, agent_id: Any) -> bool:
    """The install allows ``agent_id`` to use the pack."""
    try:
        return agent_id is not None and int(agent_id) in installed.agents
    except (TypeError, ValueError):
        return False


def tool_id_for(pack_name: str) -> str:
    """The ``workspace_tool_config.tool_id`` an installed pack is kept under."""
    return f"{TOOL_ID_PREFIX}{pack_name}"


def on_own_session(work: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Run ``work(db, ...)`` on a session of its own, closed afterwards. A call's key read and
    audit row commit here, never on the turn's session, and run off the event loop."""
    from core.database.database import SessionLocal

    db = SessionLocal()
    try:
        return work(db, *args, **kwargs)
    finally:
        db.close()


def _rows(db: Any, workspace_id: Any) -> Any:
    from core.models.tool_assignments import WorkspaceToolConfig

    return db.query(WorkspaceToolConfig).filter(
        WorkspaceToolConfig.workspace_id == _uuid(workspace_id),
        WorkspaceToolConfig.tool_id.like(f"{TOOL_ID_PREFIX}%"),
    )


def _installed(row: Any) -> Optional[InstalledPack]:
    try:
        pack = parse_pack((row.configuration or {}).get(PACK_KEY))
    except PackError:
        logger.warning("[partner-tools] the pack stored as %s no longer fits the format; it is not offered", row.tool_id)
        return None
    if tool_id_for(pack.name) != row.tool_id:
        logger.warning("[partner-tools] the pack stored as %s names itself %s; it is not offered", row.tool_id, pack.name)
        return None
    cfg = row.configuration or {}
    raw_module_id = cfg.get(MODULE_ID_KEY)
    module_id = raw_module_id if isinstance(raw_module_id, str) and raw_module_id else None
    return InstalledPack(pack, row.credential_id, _agent_ids(cfg.get(AGENTS_KEY)), module_id=module_id, workflows=cfg.get(WORKFLOWS_KEY) is True)


def installed_packs(db: Any, workspace_id: Any, names: Optional[Iterable[str]] = None) -> List[InstalledPack]:
    """The workspace's installed, enabled packs (only those in ``names`` when given), by name."""
    from core.models.tool_assignments import WorkspaceToolConfig

    query = _rows(db, workspace_id).filter(WorkspaceToolConfig.enabled.is_(True))
    if names is not None:
        query = query.filter(WorkspaceToolConfig.tool_id.in_([tool_id_for(name) for name in names]))
    found = [_installed(row) for row in query.order_by(WorkspaceToolConfig.tool_id, WorkspaceToolConfig.id).all()]
    return [pack for pack in found if pack is not None]


def installed_module_packs(db: Any, workspace_id: Any) -> List[InstalledPack]:
    """Enabled packs owned by a module (``configuration->>'module_id' IS NOT NULL``) in ``workspace_id``."""
    from core.models.tool_assignments import WorkspaceToolConfig

    rows = (
        _rows(db, workspace_id)
        .filter(
            WorkspaceToolConfig.enabled.is_(True),
            WorkspaceToolConfig.configuration.op("->>")(MODULE_ID_KEY).isnot(None),
        )
        .order_by(WorkspaceToolConfig.tool_id, WorkspaceToolConfig.id)
        .all()
    )
    return [pack for row in rows if (pack := _installed(row)) is not None and pack.module_id]


def _check_credential(db: Any, workspace_id: Any, credential_id: int, pack: Optional[PartnerPack] = None) -> None:
    from core.models.credentials import Credential, CredentialType

    found = (db.query(Credential, CredentialType.name)
             .join(CredentialType, Credential.credential_type_id == CredentialType.id)
             .filter(Credential.id == int(credential_id)).first())
    if found is None or not same_workspace(found[0].workspace_id, workspace_id) or not found[0].is_active:
        raise PackError("That credential is not one of this workspace's active credentials.")
    cred_type = found[1]
    if pack is not None and pack.is_v2:
        if pack.auth_driver and cred_type != pack.auth_driver:
            raise PackError(f"Pack '{pack.name}' requires a '{pack.auth_driver}' credential, got '{cred_type}'.")
        if cred_type not in SUPPORTED_V2_CREDENTIAL_TYPES:
            raise PackError(f"Unsupported credential type '{cred_type}' for v2 partner pack.")
        return
    if cred_type != CREDENTIAL_TYPE:
        raise PackError(f"A pack's credential must be of the type '{CREDENTIAL_TYPE}': a base URL and an API key.")


def install_pack(db: Any, workspace_id: Any, pack: PartnerPack, credential_id: int,
                 agent_ids: Sequence[int] = (), *, workflows: bool = False) -> InstalledPack:
    """Install ``pack`` in the workspace, or replace the one of its name, for the agents named in
    ``agent_ids`` (PRD-318 US-102 D11: writes both the pack row and each agent's ``partner_packs``
    list in one transaction). Raises :class:`PackError` if the credential is invalid, an agent is
    not this workspace's, or any target agent already has the maximum 10 connectors."""
    from core.models.tool_assignments import WorkspaceToolConfig
    from modules.tools.mcp_out.agent_grants import checked_agents_for_grant, sync_agent_config_grants
    from modules.tools.partner.offer import CONFIG_KEY as PARTNER_CONFIG_KEY, MAX_PACKS_PER_AGENT

    requested_ids = _agent_ids(list(agent_ids))
    if len(requested_ids) > MAX_AGENTS_PER_PACK:
        raise PackError(f"A pack may be allowed to at most {MAX_AGENTS_PER_PACK} agents.")
    _check_credential(db, workspace_id, credential_id, pack=pack)

    tool_id = tool_id_for(pack.name)
    row = _rows(db, workspace_id).filter(WorkspaceToolConfig.tool_id == tool_id).with_for_update().first()
    existing_cfg = row.configuration if row is not None and isinstance(row.configuration, dict) else {}
    existing_module_id = existing_cfg.get(MODULE_ID_KEY)
    if existing_module_id:
        raise PackError(
            f"Pack '{pack.name}' belongs to module '{existing_module_id}' and cannot be replaced here. "
            f"Use PATCH /api/partner-packs/{pack.name}/credential to attach or change its credential."
        )

    previous_ids = _agent_ids(existing_cfg.get(AGENTS_KEY))
    granted_agents = checked_agents_for_grant(
        db,
        workspace_id,
        requested_ids,
        already=previous_ids,
        error_cls=PackError,
        missing_message="Agents {missing} are not this workspace's agents.",
    )
    final_agent_ids = tuple(sorted(granted_agents.keys()))

    # Validate max-per-agent and update agent configurations BEFORE committing (one atomic txn).
    sync_agent_config_grants(
        db,
        workspace_id,
        config_key=PARTNER_CONFIG_KEY,
        entry_name=pack.name,
        agents=granted_agents,
        previous_ids=previous_ids,
        max_per_agent=MAX_PACKS_PER_AGENT,
        error_cls=PackError,
        item_noun="connectors",
        case_insensitive=False,
    )

    if row is None:
        row = WorkspaceToolConfig(workspace_id=_uuid(workspace_id), tool_id=tool_id, display_name=pack.title)
        db.add(row)
    row.display_name, row.enabled, row.credential_id = pack.title, True, int(credential_id)
    row.configuration = {PACK_KEY: pack.as_stored(), AGENTS_KEY: list(final_agent_ids), WORKFLOWS_KEY: workflows}
    row.cached_metadata = {"version": pack.version, "tools": [tool.name for tool in pack.tools]}
    db.commit()
    logger.info("[partner-tools] pack %s %s installed in workspace %s for %d agent(s)", pack.name, pack.version,
                workspace_id, len(final_agent_ids))
    return InstalledPack(pack, int(credential_id), final_agent_ids, workflows=workflows)


def set_pack_credential(db: Any, workspace_id: Any, name: str, credential_id: int) -> Optional[InstalledPack]:
    """Attach ``credential_id`` to an already-installed pack in ``workspace_id`` (PRD-297 US-202).

    Preserves the pack definition, ``module_id`` ownership, and any existing agent list. Returns None when no
    pack of ``name`` exists in ``workspace_id``; raises :class:`PackError` if the credential is invalid."""
    from core.models.tool_assignments import WorkspaceToolConfig

    row = _rows(db, workspace_id).filter(WorkspaceToolConfig.tool_id == tool_id_for(name)).first()
    if row is None:
        return None
    installed = _installed(row)
    if installed is None:
        raise PackError(f"The stored pack '{name}' is invalid and cannot be updated.")
    _check_credential(db, workspace_id, credential_id, pack=installed.pack)
    row.credential_id = int(credential_id)
    db.commit()
    return InstalledPack(installed.pack, int(credential_id), installed.agents, module_id=installed.module_id, workflows=installed.workflows)


def remove_pack(db: Any, workspace_id: Any, name: str) -> bool:
    """Remove the workspace's pack of that name and revoke it from every agent in one transaction;
    False when there was none. Refuses module-owned packs with :class:`PackError` (PRD-318 US-102.6)."""
    from core.models.tool_assignments import WorkspaceToolConfig
    from modules.tools.mcp_out.agent_grants import revoke_agent_config_grant
    from modules.tools.partner.offer import CONFIG_KEY as PARTNER_CONFIG_KEY

    row = _rows(db, workspace_id).filter(WorkspaceToolConfig.tool_id == tool_id_for(name)).first()
    if row is None:
        return False
    cfg = row.configuration if isinstance(row.configuration, dict) else {}
    module_id = cfg.get(MODULE_ID_KEY)
    if isinstance(module_id, str) and module_id:
        raise PackError(
            f"Connector '{name}' belongs to module '{module_id}' and cannot be removed here."
        )
    revoke_agent_config_grant(
        db,
        workspace_id,
        config_key=PARTNER_CONFIG_KEY,
        entry_name=name,
        case_insensitive=False,
    )
    db.delete(row)
    db.commit()
    return True


def credential_fields(db: Any, workspace_id: Any, credential_id: Optional[int]) -> Dict[str, Any]:
    """The pack's credential, decrypted for one call. The store audits the read. Raises
    :class:`PartnerRefusal` when the credential is gone, another workspace's, inactive or expired."""
    from core.credentials.service import CredentialNotFoundError, CredentialStore, CredentialValidationError

    missing = PartnerRefusal(NO_CREDENTIAL, "The pack has no credential in this workspace: install it again with one.")
    if credential_id is None:
        raise missing
    store = CredentialStore(db)
    credential = store.get_credential(int(credential_id))
    if credential is None or not same_workspace(credential.workspace_id, workspace_id):
        raise missing
    try:
        return store.get_decrypted_credential(credential.id, service_name=SERVICE_NAME)
    except CredentialNotFoundError:
        raise missing from None
    except CredentialValidationError:  # inactive or expired; the store's words name the credential
        raise PartnerRefusal(NO_CREDENTIAL, "The pack's credential is inactive or has expired.") from None


async def _until_told(refresh: Awaitable[str]) -> str:
    """The driver's answer, once the notice it may have started is out. That notice is a task of the loop this call
    alone runs on: the loop ends with the call, and would drop a notice still on its way to Slack or Telegram."""
    try:
        return await refresh
    finally:
        started = asyncio.all_tasks() - {asyncio.current_task()}
        if started:
            await asyncio.wait(started, timeout=NOTICE_SECONDS)


def _current_oauth_token(db: Any, workspace_id: Any, credential_id: int, acting_user_id: Optional[str]) -> Optional[str]:
    """The stored connection's token, refreshed and stored again when it has run out; None for a connection kept
    in an outside vault, which renews its own. One already marked expired is refused as it was then: the provider
    is not asked again, nor the workspace told again, until somebody reconnects or edits it. Run in a thread: the
    driver's requests get a loop of their own."""
    from core.credentials.drivers.oauth2_pkce import OAuthTokenExpiredError, get_or_refresh_access_token
    from core.credentials.external_sources import SOURCE_INTERNAL
    from core.models.credentials import Credential

    credential = db.get(Credential, int(credential_id))
    if credential is None or not same_workspace(credential.workspace_id, workspace_id):
        raise PartnerRefusal(NO_CREDENTIAL, "The OAuth connection is no longer in this workspace.")
    if (credential.source_kind or SOURCE_INTERNAL) != SOURCE_INTERNAL:
        return None
    if credential.test_status == "expired":
        raise OAuthTokenExpiredError(credential.test_message or "The OAuth connection has expired; reconnect required.")
    return asyncio.run(_until_told(get_or_refresh_access_token(
        db, credential=credential, workspace_id=workspace_id, acting_user_id=acting_user_id)))


async def oauth_access_token(fields: Mapping[str, Any], *, workspace_id: Any, credential_id: Optional[int],
                             acting_user_id: Optional[str], denied: str, failed: str) -> str:
    """The access token one call sends for the OAuth connection ``fields``. One with an expiry is asked of the
    driver, which refreshes it when it has run out, marks the connection expired when the provider refuses that,
    and tells the workspace (PRD-295 S1.1). Raises :class:`PartnerRefusal`: ``denied`` for another person's
    connection, ``failed`` when there is no token to send."""
    from core.credentials.drivers.oauth2_pkce import OAuth2DriverError, assert_token_access_allowed

    try:
        assert_token_access_allowed(fields, acting_user_id=acting_user_id)
    except OAuth2DriverError as exc:
        raise PartnerRefusal(denied, str(exc), 403) from None
    token = str(fields.get("access_token") or "").strip()
    if fields.get("expires_at") and credential_id is not None:
        try:
            token = await asyncio.to_thread(
                on_own_session, _current_oauth_token, workspace_id, credential_id, acting_user_id) or token
        except OAuth2DriverError as exc:
            raise PartnerRefusal(failed, str(exc)) from None
        except PartnerRefusal:
            raise
        except Exception:  # noqa: BLE001 — logged; the call is refused clearly and nothing is sent
            logger.exception("[partner-tools] the token of OAuth connection %s could not be refreshed", credential_id)
            raise PartnerRefusal(failed, "The OAuth connection's token could not be refreshed.") from None
    if not token:
        raise PartnerRefusal(failed, "The OAuth connection has no active access token.")
    return token


def github_accepted(db: Any, workspace_id: Any, credential_id: int) -> None:
    """GitHub just granted the pack's App a token, so an ``expired`` mark on it is out of date."""
    from core.credentials.drivers.audit import clear_credential_expired
    from core.credentials.drivers.github_app import ACCEPTED_AGAIN_MESSAGE
    from core.models.credentials import Credential

    credential = db.get(Credential, int(credential_id))
    if credential is not None and same_workspace(credential.workspace_id, workspace_id):
        clear_credential_expired(db, credential=credential, message=ACCEPTED_AGAIN_MESSAGE)


def record_call(db: Any, credential_id: int, *, tool: str, operation: str, status_code: Optional[int],
                duration_ms: int, success: bool, agent_id: Any, error_code: Optional[str] = None) -> None:
    """The audit row for one call that read the key: which tool, the partner's status code and
    how long it took. Never the key, a header or the arguments."""
    from core.models.credentials import Credential, CredentialAuditLog

    ws_id = db.query(Credential.workspace_id).filter(Credential.id == int(credential_id)).scalar()
    db.add(CredentialAuditLog(
        credential_id=int(credential_id), workspace_id=ws_id, action=AUDIT_ACTION, success=bool(success),
        error_message=error_code,
        audit_metadata={"service": SERVICE_NAME, "tool": tool, "operation": operation, "status_code": status_code,
                        "duration_ms": int(duration_ms), "agent_id": agent_id},
        created_at=datetime.utcnow(),
    ))
    db.commit()


__all__ = ["AGENTS_KEY", "AUDIT_ACTION", "CREDENTIAL_TYPE", "InstalledPack", "MAX_AGENTS_PER_PACK",
           "MODULE_ID_KEY", "NO_CREDENTIAL", "SERVICE_NAME", "TOOL_ID_PREFIX", "credential_fields",
           "github_accepted", "install_pack", "installed_packs", "may_use", "on_own_session", "record_call", "remove_pack", "same_workspace",
           "set_pack_credential", "tool_id_for"]
