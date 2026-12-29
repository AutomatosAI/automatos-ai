"""PRD-277 US-102: what each edition does, as named capabilities.

``config.AUTH_EDITION`` names the edition (``local``, ``saas`` or ``enterprise``). Code
that needs to know whether billing is on, or whether a request with no credential is the
operator, asks for that capability here instead of comparing the edition. A new edition
then has to state every answer on purpose; it cannot inherit ``saas``'s answers by
falling through a ``== "local"`` check.

``enterprise`` (PRD-277 US-103) is a self-hosted install whose people sign in through the
organisation's own identity provider. Its row is decided (PRD-277 §5.1, D-7, D-12, D-13
and the owner's answers G-1 to G-8 in ``PRD-277-EDITION-CHECKS.md``). Start-up refuses it
only when it is half-configured, naming what is missing (``core/edition_start_up.py``).

``docs/PRDS/PRD-277-EDITION-CHECKS.md`` lists every call site that compares the
edition and the one capability it maps to. Outside ``config.py``, this module, the
migrations and the tests, no code compares the edition or reads its old helpers
(``tests/test_prd277_no_raw_edition_checks.py``). Each ``local`` and ``saas`` value below
is today's behaviour for that edition; each ``enterprise`` value is the decided one. Code
that only reports the edition's name reads ``current_name``.

``capabilities_for`` is strict: an edition with no row is refused (``UnknownEdition``),
never given another edition's answers. ``current`` follows the flag's own rule
(PRD-277 §5.1, ``config.py``): the name is trimmed and lower-cased, and a value with
no row is ``saas``, so a value a test patches in decides what the old comparisons did.

**Automatos's hosted services** (PRD-277 US-704, D-12). Each one the code calls has its own
capability: ``calls_theme_revocations``, ``calls_cloud_sync`` and ``calls_cloud_items``. In
``local`` and ``saas`` the row decides them, and no setting can change them. In an edition whose
row has ``hosted_services_by_setting`` (``enterprise``), the row holds each one off, and
``current`` gives each one its setting's value (``HOSTED_SERVICE_SETTINGS``): on only for a
plain true form (``SWITCH_ON``), off for anything else, so a malformed value never reads as on
(``core/edition_start_up.py`` refuses one at start). ``with_hosted_service_settings`` is that one
rule.

**Device pairing** (PRD-277 US-601, D-7). In an edition whose row has ``device_pairing_by_setting``
(``enterprise``), ``current`` keeps ``device_pairing`` off by default and turns it on only while
``ENTERPRISE_DEVICE_PAIRING`` (``DEVICE_PAIRING_SETTING``) is a plain on form; ``config.py`` defaults
it to off when unset, and a malformed value reads as off. ``local`` and ``saas`` ignore it
(``with_device_pairing_setting``).

Importing this module reads no setting and imports no config, so ``config.py`` can
use it while it is being built.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, FrozenSet, Mapping, Tuple

EDITION_LOCAL = "local"
EDITION_SAAS = "saas"
EDITION_ENTERPRISE = "enterprise"

# How a person proves who they are (``EditionCapabilities.sign_in``).
SIGN_IN_NONE = "none"
SIGN_IN_CLERK = "clerk"
SIGN_IN_OIDC = "oidc"

# How a sensitive action is confirmed (``EditionCapabilities.step_up``).
STEP_UP_SKIP = "skip"
STEP_UP_CLERK_FRESHNESS = "clerk_freshness"
STEP_UP_REAUTH = "reauth"

# What Auto is told the install is (``EditionCapabilities.install_description``).
INSTALL_OWN_COMPUTER = "own_computer"
INSTALL_HOSTED = "hosted"
INSTALL_ORGANISATION = "organisation"

# Which workspace exposure profile GET /api/workspaces/current returns
# (``EditionCapabilities.exposure_profile``, PRD-284 US-301).
EXPOSURE_PLAN = "plan"
EXPOSURE_LOCAL = "local"
EXPOSURE_ENTERPRISE = "enterprise"

# Who answers "may this workspace use this module?" after a registered provider
# (``EditionCapabilities.module_entitlement``, PRD-288 §9.5).
MODULE_ENTITLEMENT_DEFAULT = "default"
MODULE_ENTITLEMENT_PLAN = "plan"


class UnknownEdition(ValueError):
    """An edition with no row in the capability table."""


@dataclass(frozen=True)
class EditionCapabilities:
    """The answers one edition gives. Each field is one question the code asks.

    sign_in: how a person proves who they are (``SIGN_IN_*``).
    anonymous_operator: a request with no credential is the install's one operator,
        its super admin and the owner of every workspace (``LOCAL_REMOTE_ACCESS``
        and ``REQUIRE_AUTH`` still decide whether that lane is open).
    multi_person: several people share the install, each with their own role, so
        one person's action is not everyone's consent.
    billing: Automatos bills the workspace (billing routes, credits, plans, plan
        limits, quotas, the trial and the power-up). Off means the install's owner
        pays the AI providers directly.
    profile_editable: a person's name and email are edited in Automatos.
    step_up: how a sensitive action is confirmed (``STEP_UP_*``).
    device_pairing: a phone or browser may pair with a one-time code and hold an
        ``amd_`` token (``LOCAL_REMOTE_ACCESS`` still decides whether it must, where the
        edition has an anonymous operator).
    device_pairing_by_setting: ``device_pairing`` is on only while the operator's
        ``DEVICE_PAIRING_SETTING`` says so (PRD-277 D-7).
    session_mode: the operator's own CLI sessions may run as agents
        (``CLI_RUNTIME_ENABLED`` still switches it on).
    hosts_automatos_cloud: this install is Automatos Cloud: it serves the public
        Marketplace, the catalogue, bundles and the theme revocation feed, posts to
        the moderation inbox and runs the isolated theme review.
    calls_theme_revocations: this install pulls Automatos's theme revocation list
        (``THEME_REVOCATIONS_URL`` still names it): the scheduled pull, the admin's sync
        status and Check now. What a pull stored (its revocations and revoked signing keys)
        still applies while it is off: each of these three stops requests, never reads.
    calls_cloud_sync: this install syncs Marketplace themes from Automatos Cloud
        (``AUTOMATOS_CLOUD_URL`` still names it): the Cloud Sync routes and the catalogue
        pull, a Cloud theme's package on install and update, and its screenshots.
    calls_cloud_items: this install requests agents, Playbooks, packages and plugins from
        Automatos Cloud: the Sync's item and plugin passes and their bundle and package
        downloads. The "Items brought from Cloud" routes read what the install holds and
        follow ``hosts_automatos_cloud``. Items arrive only in a Sync, so it needs
        ``calls_cloud_sync``.
    hosted_services_by_setting: each of the three above is off in the row and is the
        operator's own setting (``HOSTED_SERVICE_SETTINGS``, D-12).
    push_needs_consent: notifications leave through Expo's push service only once
        the operator has agreed.
    operator_is_user: the person using the app runs the server, so host detail,
        ``docker compose`` fix commands and the operator's own folders are theirs.
    guards_user_endpoints: an AI endpoint a workspace saves must be public
        ``https`` and is called through the pinned client.
    seeds_first_run_content: every boot seeds the default workspace's first-run
        content: its workspace and operator rows, Auto, the starter roster, the demo
        Playbook and the welcome Deliverable (``DEFAULT_WORKSPACE_ID`` still names it).
    chat_seeds_user_name: chat seeds the driving person's name from their ``users``
        row into Auto's state.
    install_description: what Auto is told the install is, and the Settings tabs it
        names (``INSTALL_*``).
    live_agent_named_apart: a newly created Auto Live agent gets a name of its own,
        so it is never mistaken for the hosted product's agent in a shared Retell
        dashboard.
    last_workspace_purge_deletes_person: purging the last workspace a person owns or
        belongs to also deletes that person's account.
    issues_sessions: Automatos issues and resolves its own sign-in sessions (PRD-277 Wave 3):
        an ``ams_`` token, carried by a browser in a ``__Host-`` cookie, that the bearer
        registry resolves; a request the cookie authenticates that changes something must
        come from the install's own origin. Where it is off, an ``ams_`` token belongs to no
        lane and no cookie is read.
    agent_http_own_hosts_only: an agent's ``http_request`` tool may call only the install's own
        hosts (its internal API and web hosts, and the loopback names), never Automatos's public
        API and web hosts: the platform's API is the install's own (D-12). Where it is off, those
        two hosts are on the tool's list as well (``modules/tools/execution/http_hosts.py``).
    agent_http_verifies_tls: an agent's ``http_request`` tool checks the server's certificate and
        host name on an ``https`` call (#1656). The hosted install reaches its internal hosts over
        plain ``http`` and its public hosts carry public certificates, so nothing it calls relies
        on a self-signed one. Where it is off (``local``), a certificate is not checked, so a
        self-signed one on the operator's own machine still answers.
    api_on_public_address: the API is reached on the install's one public address, the web app's
        (``FRONTEND_URL``, which start-up requires to be ``https``): every address a phone is handed
        (discovery's ``api_url`` and sign-in start, the pairing link) is built from it, never from
        the request (``services/mobile/urls.py``, PRD-277 US-602).
    requires_verified_database_tls: the API starts only when its connection to the application's
        database checks the server's certificate and host name (``DATABASE_SSLMODE=verify-full``,
        PRD-278 D-6; ``core/edition_start_up.py``). Where it is off, the two settings are the
        operator's choice and, both unset, every connection is made as before.
    device_tokens_age_out: a device token is refused, and its device revoked, once its phone's last
        pairing or sign-in on the phone is ``DEVICE_TOKEN_MAX_AGE_SETTING`` days old (PRD-277 US-601).
        Where it is off, a device token has no maximum age and the setting is never read.
    exposure_profile: which exposure profile ``GET /api/workspaces/current`` returns
        (``EXPOSURE_*``, PRD-284 US-301): ``plan`` derives it from the workspace's billing plan,
        ``local`` returns the unrestricted local-edition profile, and ``enterprise`` returns the
        unrestricted enterprise-edition profile.
    module_entitlement: who answers "may this workspace use this module?" when no provider is
        registered (``MODULE_ENTITLEMENT_*``, PRD-288 §9.5, D18): ``plan`` asks the workspace's plan,
        which gives core's default when it lists no module; ``default`` gives core's default (a
        module made only of data parts is allowed, any other is not).
    all_workspaces_admin: a system admin manages every workspace on the install from Workspace Admin
        (``/admin/workspaces``: pause, resume, delete, plans and credits), the hosted service's console
        for its tenants. The menu shows the entry only where this is on (PRD-288 US-105), as the
        browser did for the hosted edition alone; elsewhere it is off.
    page_changes_need_approval: a workspace's own version of a module's page waits until another
        workspace manager approves it, and until then everyone sees what was shown before (PRD-288
        §11.6, D42). Where it is off, a saved version is shown at once.
    optional_setup_in_attention: whether optional setup findings (unconfigured external web search,
        unanswered Expo push consent) raise red sidebar attention badges in ``GET /api/settings/attention``.
        True on local and SaaS; False on enterprise where those hosted/external features are opt-in.
    workspace_import: a workspace owner or admin may import a ``.automatos-workspace`` file into this
        install (PRD-273 §8-Q8: on for self-hosted ``local`` and ``enterprise`` installs; off on hosted
        ``saas`` in v1).
    allows_public_package_registries: whether an admin may opt a PDLC app or sandbox into standard
        read-only public package registries (PyPI/npm) per PRD-321 D4. True on ``local`` and ``saas``;
        always False on ``enterprise`` (operator-configured internal mirror only).
    pdlc_default_approval_policy: default PDLC approval policy when a workspace has not configured
        one (PRD-321 D3). ``"separate"`` on ``enterprise``; ``"flexible"`` on ``local`` and ``saas``.
    independent_approval_lock: Layer 1 non-overridable org lock mode (``LOCK_OFF``,
        ``LOCK_PRODUCTION_AND_SENSITIVE``, or ``LOCK_ALL``). Always ``"off"`` on ``local`` and
        ``saas``; defaults to ``"production_and_sensitive"`` on ``enterprise``.
    independent_approval_lock_by_setting: whether ``INDEPENDENT_APPROVAL_LOCK_SETTING`` decides
        ``independent_approval_lock`` (True on ``enterprise`` only).
    """

    sign_in: str
    anonymous_operator: bool
    multi_person: bool
    billing: bool
    profile_editable: bool
    step_up: str
    device_pairing: bool
    device_pairing_by_setting: bool
    session_mode: bool
    hosts_automatos_cloud: bool
    calls_theme_revocations: bool
    calls_cloud_sync: bool
    calls_cloud_items: bool
    calls_composio: bool
    partner_writes: bool
    core_pr_merge: bool
    allows_autonomous_webhook_triggers: bool
    allows_internal_alert_triggers: bool
    allows_coding_sandboxes: bool
    allowed_sandbox_drivers: FrozenSet[str]
    allows_byo_sandboxes: bool
    allowed_byo_sandbox_drivers: FrozenSet[str]
    allows_remote_cli_host: bool
    hosted_services_by_setting: bool
    push_needs_consent: bool
    operator_is_user: bool
    guards_user_endpoints: bool
    seeds_first_run_content: bool
    generates_first_run_credential_key: bool
    chat_seeds_user_name: bool
    install_description: str
    live_agent_named_apart: bool
    last_workspace_purge_deletes_person: bool
    issues_sessions: bool
    agent_http_own_hosts_only: bool
    agent_http_verifies_tls: bool
    api_on_public_address: bool
    requires_verified_database_tls: bool
    device_tokens_age_out: bool
    exposure_profile: str
    module_entitlement: str
    all_workspaces_admin: bool
    page_changes_need_approval: bool
    optional_setup_in_attention: bool
    workspace_import: bool
    allows_public_package_registries: bool
    pdlc_default_approval_policy: str
    independent_approval_lock: str
    independent_approval_lock_by_setting: bool
    enforces_write_account_approval: bool


_LOCAL = EditionCapabilities(
    sign_in=SIGN_IN_NONE,
    anonymous_operator=True,
    multi_person=False,
    billing=False,
    profile_editable=True,
    step_up=STEP_UP_SKIP,
    device_pairing=True,
    device_pairing_by_setting=False,
    session_mode=True,
    hosts_automatos_cloud=False,
    calls_theme_revocations=True,
    calls_cloud_sync=True,
    calls_cloud_items=True,
    calls_composio=True,
    partner_writes=True,
    core_pr_merge=True,
    allows_autonomous_webhook_triggers=True,
    allows_internal_alert_triggers=True,
    allows_coding_sandboxes=True,
    allowed_sandbox_drivers=frozenset({"docker_local"}),
    allows_byo_sandboxes=True,
    allowed_byo_sandbox_drivers=frozenset({"byo_docker_sbx", "byo_cloudflare_sandbox"}),
    allows_remote_cli_host=True,
    hosted_services_by_setting=False,
    push_needs_consent=True,
    operator_is_user=True,
    guards_user_endpoints=False,
    seeds_first_run_content=True,
    generates_first_run_credential_key=True,
    chat_seeds_user_name=True,
    install_description=INSTALL_OWN_COMPUTER,
    live_agent_named_apart=True,
    last_workspace_purge_deletes_person=False,
    issues_sessions=False,
    agent_http_own_hosts_only=False,
    agent_http_verifies_tls=False,
    api_on_public_address=False,
    requires_verified_database_tls=False,
    device_tokens_age_out=False,
    exposure_profile=EXPOSURE_LOCAL,
    module_entitlement=MODULE_ENTITLEMENT_DEFAULT,
    all_workspaces_admin=False,
    page_changes_need_approval=False,
    optional_setup_in_attention=True,
    workspace_import=True,
    allows_public_package_registries=True,
    pdlc_default_approval_policy="flexible",
    independent_approval_lock="off",
    independent_approval_lock_by_setting=False,
    enforces_write_account_approval=False,
)

_SAAS = EditionCapabilities(
    sign_in=SIGN_IN_CLERK,
    anonymous_operator=False,
    multi_person=True,
    billing=True,
    profile_editable=False,
    step_up=STEP_UP_CLERK_FRESHNESS,
    device_pairing=False,
    device_pairing_by_setting=False,
    session_mode=False,
    hosts_automatos_cloud=True,
    calls_theme_revocations=False,
    calls_cloud_sync=False,
    calls_cloud_items=False,
    calls_composio=True,
    partner_writes=True,
    core_pr_merge=True,
    allows_autonomous_webhook_triggers=True,
    allows_internal_alert_triggers=True,
    allows_coding_sandboxes=False,
    allowed_sandbox_drivers=frozenset(),
    allows_byo_sandboxes=True,
    allowed_byo_sandbox_drivers=frozenset({"byo_docker_sbx", "byo_cloudflare_sandbox"}),
    allows_remote_cli_host=True,
    hosted_services_by_setting=False,
    push_needs_consent=False,
    operator_is_user=False,
    guards_user_endpoints=True,
    seeds_first_run_content=False,
    generates_first_run_credential_key=False,
    chat_seeds_user_name=False,
    install_description=INSTALL_HOSTED,
    live_agent_named_apart=False,
    last_workspace_purge_deletes_person=True,
    issues_sessions=False,
    agent_http_own_hosts_only=False,
    agent_http_verifies_tls=True,
    api_on_public_address=False,
    requires_verified_database_tls=False,
    device_tokens_age_out=False,
    exposure_profile=EXPOSURE_PLAN,
    module_entitlement=MODULE_ENTITLEMENT_PLAN,
    all_workspaces_admin=True,
    page_changes_need_approval=False,
    optional_setup_in_attention=True,
    workspace_import=False,
    allows_public_package_registries=True,
    pdlc_default_approval_policy="flexible",
    independent_approval_lock="off",
    independent_approval_lock_by_setting=False,
    enforces_write_account_approval=False,
)

# PRD-277 §5.1 and its decisions. Each hosted service is off here, and the operator switches each
# one on with its own setting (D-12, US-704: hosted_services_by_setting). device_pairing is on while
# ENTERPRISE_DEVICE_PAIRING says so (D-7, US-601: device_pairing_by_setting). issues_sessions is on: a
# browser holds a session Automatos issues, in a cookie scripts cannot read (D-3, §5.3).
_ENTERPRISE = EditionCapabilities(
    sign_in=SIGN_IN_OIDC,
    anonymous_operator=False,
    multi_person=True,
    billing=False,
    profile_editable=False,
    step_up=STEP_UP_REAUTH,
    device_pairing=False,
    device_pairing_by_setting=True,
    session_mode=False,
    hosts_automatos_cloud=False,
    calls_theme_revocations=False,
    calls_cloud_sync=False,
    calls_cloud_items=False,
    calls_composio=False,
    partner_writes=False,
    core_pr_merge=False,
    allows_autonomous_webhook_triggers=False,
    allows_internal_alert_triggers=True,
    allows_coding_sandboxes=False,
    allowed_sandbox_drivers=frozenset({"k8s_sandbox_runner", "agentcore"}),
    allows_byo_sandboxes=False,
    allowed_byo_sandbox_drivers=frozenset({"byo_docker_sbx", "byo_cloudflare_sandbox"}),
    allows_remote_cli_host=False,
    hosted_services_by_setting=True,
    push_needs_consent=True,
    operator_is_user=False,
    guards_user_endpoints=True,
    seeds_first_run_content=False,
    generates_first_run_credential_key=False,
    chat_seeds_user_name=True,
    install_description=INSTALL_ORGANISATION,
    live_agent_named_apart=False,
    last_workspace_purge_deletes_person=False,
    issues_sessions=True,
    agent_http_own_hosts_only=True,
    agent_http_verifies_tls=True,
    api_on_public_address=True,
    requires_verified_database_tls=True,
    device_tokens_age_out=True,
    exposure_profile=EXPOSURE_ENTERPRISE,
    module_entitlement=MODULE_ENTITLEMENT_DEFAULT,
    all_workspaces_admin=False,
    page_changes_need_approval=True,
    optional_setup_in_attention=False,
    workspace_import=True,
    allows_public_package_registries=False,
    pdlc_default_approval_policy="separate",
    independent_approval_lock="production_and_sensitive",
    independent_approval_lock_by_setting=True,
    enforces_write_account_approval=True,
)

CAPABILITIES: Mapping[str, EditionCapabilities] = MappingProxyType({
    EDITION_LOCAL: _LOCAL,
    EDITION_SAAS: _SAAS,
    EDITION_ENTERPRISE: _ENTERPRISE,
})
KNOWN_EDITIONS: Tuple[str, ...] = tuple(CAPABILITIES)

# PRD-277 US-704: each hosted service's capability, and the setting that decides it where the
# row says ``hosted_services_by_setting``. Each setting names what it lets leave the install.
HOSTED_SERVICE_SETTINGS: Mapping[str, str] = MappingProxyType({
    "calls_theme_revocations": "ENTERPRISE_CALLS_THEME_REVOCATIONS",
    "calls_cloud_sync": "ENTERPRISE_CALLS_CLOUD_SYNC",
    "calls_cloud_items": "ENTERPRISE_CALLS_CLOUD_ITEMS",
    "calls_composio": "ENTERPRISE_CALLS_COMPOSIO",
})
# The forms config.py's other switches read as on ("1", "true", "yes", "on"), and their plain
# off forms. A setting's value is trimmed and lower-cased first; unset is off.
SWITCH_ON: FrozenSet[str] = frozenset({"1", "true", "yes", "on"})
SWITCH_OFF: FrozenSet[str] = frozenset({"", "0", "false", "no", "off"})
# PRD-277 US-601: whether phones may pair, where the row says ``device_pairing_by_setting``.
DEVICE_PAIRING_SETTING = "ENTERPRISE_DEVICE_PAIRING"
# PRD-277 US-601: the most days a device token lives, where the row says ``device_tokens_age_out``.
DEVICE_TOKEN_MAX_AGE_SETTING = "ENTERPRISE_DEVICE_TOKEN_MAX_AGE_DAYS"
# Track A / IDEA-050 Layer 1: non-overridable org lock for independent approvals on enterprise.
INDEPENDENT_APPROVAL_LOCK_SETTING = "ENTERPRISE_LOCK_INDEPENDENT_APPROVAL"
LOCK_OFF = "off"
LOCK_PRODUCTION_AND_SENSITIVE = "production_and_sensitive"
LOCK_ALL = "all"
INDEPENDENT_APPROVAL_LOCK_MODES: FrozenSet[str] = frozenset({
    LOCK_OFF, LOCK_PRODUCTION_AND_SENSITIVE, LOCK_ALL,
})
# What the install started as (``started_as``), where the pairing setting is part of it.
STARTED_AS_SEPARATOR = ":"
STARTED_PAIRING_ON = "pairing_on"
STARTED_PAIRING_OFF = "pairing_off"


def _switch_text(value: Any) -> str:
    return str("" if value is None else value).strip().lower()


def is_switched_on(value: Any) -> bool:
    """True only for a plain on form (``SWITCH_ON``); off for anything else, a malformed value included."""
    return _switch_text(value) in SWITCH_ON


def _default_true_switch(value: Any) -> bool:
    """True unless explicitly set to a plain off form (e.g. ``False``, ``"false"``, ``"0"``)."""
    if value is None:
        return True
    if isinstance(value, bool):
        return value
    return _switch_text(value) not in SWITCH_OFF


def is_switch_form(value: Any) -> bool:
    """True for a plain on or off form: what start-up accepts for a hosted service's setting."""
    return _switch_text(value) in SWITCH_ON | SWITCH_OFF


def with_hosted_service_settings(
    capabilities: EditionCapabilities, settings: Mapping[str, Any],
) -> EditionCapabilities:
    """``capabilities``, with each hosted service its setting's value where the row says so.

    The one place a setting and an edition combine. Where ``hosted_services_by_setting`` is off
    (``local``, ``saas``) the row is returned as it is, whatever ``settings`` hold. Elsewhere each
    capability in ``HOSTED_SERVICE_SETTINGS`` is on only when its setting is a plain on form.
    ``settings`` maps each setting's name to its value; a missing one is off.
    """
    if not capabilities.hosted_services_by_setting:
        return capabilities
    switched = {field: is_switched_on(settings.get(name)) for field, name in HOSTED_SERVICE_SETTINGS.items()}
    return replace(capabilities, **switched)


def with_device_pairing_setting(capabilities: EditionCapabilities, value: Any) -> EditionCapabilities:
    """``capabilities``, with ``device_pairing`` on only when ``value`` is a plain on form, where the row says so.

    The one place ``ENTERPRISE_DEVICE_PAIRING`` and an edition combine. Where
    ``device_pairing_by_setting`` is off (``local``, ``saas``) the row is returned as it is.
    """
    if not capabilities.device_pairing_by_setting:
        return capabilities
    return replace(capabilities, device_pairing=is_switched_on(value))


def is_independent_approval_lock_form(value: Any) -> bool:
    """True when ``value`` is unset/blank (uses default) or a valid Layer 1 org lock mode."""
    cleaned = _switch_text(value)
    return not cleaned or cleaned in INDEPENDENT_APPROVAL_LOCK_MODES


def with_independent_approval_lock_setting(capabilities: EditionCapabilities, value: Any) -> EditionCapabilities:
    """Apply ``ENTERPRISE_LOCK_INDEPENDENT_APPROVAL`` where ``independent_approval_lock_by_setting`` is on.

    Malformed values fail closed to ``LOCK_PRODUCTION_AND_SENSITIVE`` on enterprise; ignored elsewhere.
    """
    if not capabilities.independent_approval_lock_by_setting:
        return capabilities
    cleaned = _switch_text(value)
    mode = cleaned if cleaned in INDEPENDENT_APPROVAL_LOCK_MODES else LOCK_PRODUCTION_AND_SENSITIVE
    return replace(capabilities, independent_approval_lock=mode)


def capabilities_for(edition: str) -> EditionCapabilities:
    """The capabilities of ``edition``; ``UnknownEdition`` for one with no row.

    The name must match exactly: ``config.py`` has already trimmed and lower-cased it.
    """
    try:
        return CAPABILITIES[edition]
    except (KeyError, TypeError):
        raise UnknownEdition(f"no capabilities are defined for the edition {edition!r}") from None


def current_name() -> str:
    """The running edition's name, for code that reports it and switches nothing.

    Reads ``config.AUTH_EDITION`` on every call. As ``config.py`` does at load, the
    name is trimmed and lower-cased and a value with no row is ``saas``. Code that
    decides something asks ``current()`` for a capability instead of comparing this.
    """
    from config import config

    name = str(getattr(config, "AUTH_EDITION", "") or "").strip().lower()
    return name if name in CAPABILITIES else EDITION_SAAS


def started_as() -> str:
    """What the install is starting as: the edition's name and, where a setting decides pairing, whether it pairs.

    ``local`` and ``saas`` are their names. ``enterprise`` is ``enterprise:pairing_on`` or
    ``enterprise:pairing_off`` (``ENTERPRISE_DEVICE_PAIRING``). PRD-277 US-601 records it at every
    start (``services/mobile/edition_change.py``).
    """
    name = current_name()
    if not CAPABILITIES[name].device_pairing_by_setting:
        return name
    pairing = STARTED_PAIRING_ON if current().device_pairing else STARTED_PAIRING_OFF
    return f"{name}{STARTED_AS_SEPARATOR}{pairing}"


def started_as_another(earlier: str) -> bool:
    """Whether ``earlier``, what the install last started as (``started_as``), is not what it starts as now.

    The one comparison of edition names outside this module's capabilities: PRD-277 US-601
    revokes every paired device when it is true (``services/mobile/edition_change.py``).
    """
    return earlier != started_as()


def started_as_another_edition(earlier: str) -> bool:
    """Whether ``earlier`` names another edition, not only another pairing state of this one."""
    return earlier.split(STARTED_AS_SEPARATOR, 1)[0] != current_name()


def current() -> EditionCapabilities:
    """The running edition's capabilities, with the operator's settings where its row takes them.

    Reads the edition, and those settings (the hosted services', and device pairing's), on every
    call rather than once at import, so a test that patches ``config.AUTH_EDITION`` or a setting
    sees the matching capabilities (``current_name``).
    """
    row = CAPABILITIES[current_name()]
    if not (row.hosted_services_by_setting or row.device_pairing_by_setting or row.independent_approval_lock_by_setting):
        return row
    from config import config

    settings = {name: getattr(config, name, None) for name in HOSTED_SERVICE_SETTINGS.values()}
    hosted = with_hosted_service_settings(row, settings)
    paired = with_device_pairing_setting(hosted, getattr(config, DEVICE_PAIRING_SETTING, None))
    locked = with_independent_approval_lock_setting(
        paired, getattr(config, INDEPENDENT_APPROVAL_LOCK_SETTING, None),
    )
    partner_writes = bool(getattr(config, "ENTERPRISE_PARTNER_WRITES_ENABLED", False))
    core_pr_merge = bool(getattr(config, "ENTERPRISE_CORE_PR_MERGE_ENABLED", False))
    coding_sandboxes = bool(getattr(config, "ENTERPRISE_CODING_SANDBOXES_ENABLED", False))
    internal_alerts = _default_true_switch(getattr(config, "ENTERPRISE_INTERNAL_ALERT_TRIGGERS_ENABLED", True))
    return replace(
        locked,
        partner_writes=partner_writes,
        core_pr_merge=core_pr_merge,
        allows_coding_sandboxes=coding_sandboxes,
        allows_internal_alert_triggers=internal_alerts,
    )


def cli_runtime_active(cfg: object) -> bool:
    """Whether CLI session mode (local) or outbound-polling remote cli-host (SaaS/local) is enabled."""
    if bool(getattr(cfg, "CLI_RUNTIME_ENABLED", False)):
        return True
    return bool(getattr(cfg, "REMOTE_CLI_HOST_ENABLED", False)) and bool(
        getattr(current(), "allows_remote_cli_host", False)
    )


def is_remote_multi_person_cli_host(cfg: object) -> bool:
    """True when multi-person remote cli-host mode is active (SaaS with REMOTE_CLI_HOST_ENABLED)."""
    return (
        bool(current().multi_person)
        and bool(getattr(cfg, "REMOTE_CLI_HOST_ENABLED", False))
        and not bool(getattr(cfg, "CLI_RUNTIME_ENABLED", False))
    )


__all__ = [
    "CAPABILITIES",
    "DEVICE_PAIRING_SETTING",
    "DEVICE_TOKEN_MAX_AGE_SETTING",
    "EDITION_ENTERPRISE",
    "EDITION_LOCAL",
    "EDITION_SAAS",
    "EXPOSURE_ENTERPRISE",
    "EXPOSURE_LOCAL",
    "EXPOSURE_PLAN",
    "HOSTED_SERVICE_SETTINGS",
    "INDEPENDENT_APPROVAL_LOCK_MODES",
    "INDEPENDENT_APPROVAL_LOCK_SETTING",
    "INSTALL_HOSTED",
    "INSTALL_ORGANISATION",
    "INSTALL_OWN_COMPUTER",
    "KNOWN_EDITIONS",
    "LOCK_ALL",
    "LOCK_OFF",
    "LOCK_PRODUCTION_AND_SENSITIVE",
    "MODULE_ENTITLEMENT_DEFAULT",
    "MODULE_ENTITLEMENT_PLAN",
    "SIGN_IN_CLERK",
    "SIGN_IN_NONE",
    "SIGN_IN_OIDC",
    "STARTED_AS_SEPARATOR",
    "STARTED_PAIRING_OFF",
    "STARTED_PAIRING_ON",
    "STEP_UP_CLERK_FRESHNESS",
    "STEP_UP_REAUTH",
    "STEP_UP_SKIP",
    "SWITCH_OFF",
    "SWITCH_ON",
    "EditionCapabilities",
    "UnknownEdition",
    "capabilities_for",
    "cli_runtime_active",
    "current",
    "current_name",
    "is_independent_approval_lock_form",
    "is_remote_multi_person_cli_host",
    "is_switch_form",
    "is_switched_on",
    "started_as",
    "started_as_another",
    "started_as_another_edition",
    "with_device_pairing_setting",
    "with_hosted_service_settings",
    "with_independent_approval_lock_setting",
]
