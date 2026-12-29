"""PRD-277 US-102 and US-103: the capability truth table for every edition.

Every capability is pinned for ``local`` and ``saas`` to what the code does now
(docs/PRDS/PRD-277-EDITION-CHECKS.md, one row per call site), and for ``enterprise``
to what was decided (PRD-277 §5.1, D-7, D-12, D-13, and G-1 to G-8 in that file).
Adding a capability without pinning it here fails ``test_every_capability_is_pinned``;
changing an answer fails it too. ``capabilities_for`` refuses any other edition.
``current()`` follows the flag's own rule instead (PRD-277 §5.1): trimmed, lower-cased,
and ``saas`` for a value with no row, as ``config.py`` does at load.
"""
from __future__ import annotations

import ast
import dataclasses
from pathlib import Path

import pytest

from core import editions
from core.editions import (
    CAPABILITIES,
    KNOWN_EDITIONS,
    EditionCapabilities,
    UnknownEdition,
    capabilities_for,
)

TRUTH_TABLE = {
    "local": {
        "sign_in": "none",
        "anonymous_operator": True,
        "multi_person": False,
        "billing": False,
        "profile_editable": True,
        "step_up": "skip",
        "device_pairing": True,
        "device_pairing_by_setting": False,
        "session_mode": True,
        "hosts_automatos_cloud": False,
        "calls_theme_revocations": True,
        "calls_cloud_sync": True,
        "calls_cloud_items": True,
        "calls_composio": True,
        "partner_writes": True,
        "core_pr_merge": True,
        "allows_autonomous_webhook_triggers": True,
        "allows_internal_alert_triggers": True,
        "allows_coding_sandboxes": True,
        "allowed_sandbox_drivers": frozenset({"docker_local"}),
        "allows_byo_sandboxes": True,
        "allowed_byo_sandbox_drivers": frozenset({"byo_docker_sbx", "byo_cloudflare_sandbox"}),
        "allows_remote_cli_host": True,
        "hosted_services_by_setting": False,
        "push_needs_consent": True,
        "operator_is_user": True,
        "guards_user_endpoints": False,
        "seeds_first_run_content": True,
        "generates_first_run_credential_key": True,
        "chat_seeds_user_name": True,
        "install_description": "own_computer",
        "live_agent_named_apart": True,
        "last_workspace_purge_deletes_person": False,
        "issues_sessions": False,
        "agent_http_own_hosts_only": False,
        "agent_http_verifies_tls": False,
        "api_on_public_address": False,
        "requires_verified_database_tls": False,
        "device_tokens_age_out": False,
        "exposure_profile": "local",
        "module_entitlement": "default",
        "all_workspaces_admin": False,
        "page_changes_need_approval": False,
        "optional_setup_in_attention": True,
        "workspace_import": True,
        "allows_public_package_registries": True,
        "pdlc_default_approval_policy": "flexible",
        "independent_approval_lock": "off",
        "independent_approval_lock_by_setting": False,
        "enforces_write_account_approval": False,
    },
    "saas": {
        "sign_in": "clerk",
        "anonymous_operator": False,
        "multi_person": True,
        "billing": True,
        "profile_editable": False,
        "step_up": "clerk_freshness",
        "device_pairing": False,
        "device_pairing_by_setting": False,
        "session_mode": False,
        "hosts_automatos_cloud": True,
        "calls_theme_revocations": False,
        "calls_cloud_sync": False,
        "calls_cloud_items": False,
        "calls_composio": True,
        "partner_writes": True,
        "core_pr_merge": True,
        "allows_autonomous_webhook_triggers": True,
        "allows_internal_alert_triggers": True,
        "allows_coding_sandboxes": False,
        "allowed_sandbox_drivers": frozenset(),
        "allows_byo_sandboxes": True,
        "allowed_byo_sandbox_drivers": frozenset({"byo_docker_sbx", "byo_cloudflare_sandbox"}),
        "allows_remote_cli_host": True,
        "hosted_services_by_setting": False,
        "push_needs_consent": False,
        "operator_is_user": False,
        "guards_user_endpoints": True,
        "seeds_first_run_content": False,
        "generates_first_run_credential_key": False,
        "chat_seeds_user_name": False,
        "install_description": "hosted",
        "live_agent_named_apart": False,
        "last_workspace_purge_deletes_person": True,
        "issues_sessions": False,
        "agent_http_own_hosts_only": False,
        "agent_http_verifies_tls": True,
        "api_on_public_address": False,
        "requires_verified_database_tls": False,
        "device_tokens_age_out": False,
        "exposure_profile": "plan",
        "module_entitlement": "plan",
        "all_workspaces_admin": True,
        "page_changes_need_approval": False,
        "optional_setup_in_attention": True,
        "workspace_import": False,
        "allows_public_package_registries": True,
        "pdlc_default_approval_policy": "flexible",
        "independent_approval_lock": "off",
        "independent_approval_lock_by_setting": False,
        "enforces_write_account_approval": False,
    },
    "enterprise": {
        "sign_in": "oidc",                              # §5.1
        "anonymous_operator": False,                    # §5.1: never
        "multi_person": True,                           # §5.1
        "billing": False,                               # §5.1, FR-24
        "profile_editable": False,                      # §5.1: the IdP owns it
        "step_up": "reauth",                            # D-13
        "device_pairing": False,                        # D-7: off by default until ENTERPRISE_DEVICE_PAIRING=true
        "device_pairing_by_setting": True,              # US-601, §5.10: the setting decides it
        "session_mode": False,                          # §5.1
        "hosts_automatos_cloud": False,                 # §5.1
        "calls_theme_revocations": False,               # D-12, US-704: off until the operator switches it on
        "calls_cloud_sync": False,                      # D-12, US-704
        "calls_cloud_items": False,                     # D-12, US-704
        "calls_composio": False,                        # PRD-295 D1: off until ENTERPRISE_CALLS_COMPOSIO=true
        "partner_writes": False,                        # PRD-295 D7: off until ENTERPRISE_PARTNER_WRITES_ENABLED=true
        "core_pr_merge": False,                         # PRD-295 S2.3: off until ENTERPRISE_CORE_PR_MERGE_ENABLED=true
        "allows_autonomous_webhook_triggers": False,    # PRD-295 S2.4: enterprise signals stay ticket-only
        "allows_internal_alert_triggers": True,         # PRD-324 §9 Q2: in-cluster Alertmanager enabled by default
        "allows_coding_sandboxes": False,               # PRD-296 S2.1: off until ENTERPRISE_CODING_SANDBOXES_ENABLED=true
        "allowed_sandbox_drivers": frozenset({"k8s_sandbox_runner", "agentcore"}),  # PRD-296: enterprise runners
        "allows_byo_sandboxes": False,
        "allowed_byo_sandbox_drivers": frozenset({"byo_docker_sbx", "byo_cloudflare_sandbox"}),
        "allows_remote_cli_host": False,
        "hosted_services_by_setting": True,             # D-12, US-704: each one is its own setting
        "push_needs_consent": True,                     # G-1
        "operator_is_user": False,                      # G-2
        "guards_user_endpoints": True,                  # G-3
        "seeds_first_run_content": False,               # G-4
        "generates_first_run_credential_key": False,    # PRD-281 / PRD-295 S0.2: never auto-generate outside local
        "chat_seeds_user_name": True,                   # G-6
        "install_description": "organisation",          # G-5
        "live_agent_named_apart": False,                # G-7
        "last_workspace_purge_deletes_person": False,   # G-8: never
        "issues_sessions": True,                        # D-3, §5.3 (Wave 3)
        "agent_http_own_hosts_only": True,              # D-12 (#1605): the platform's API is the install's
        "agent_http_verifies_tls": True,                # #1656: TLS verification stays on (AGENTS.md)
        "api_on_public_address": True,                  # US-602: one public origin, FRONTEND_URL
        "requires_verified_database_tls": True,         # PRD-278 D-6: DATABASE_SSLMODE=verify-full
        "device_tokens_age_out": True,                  # US-601: ENTERPRISE_DEVICE_TOKEN_MAX_AGE_DAYS, 90 by default
        "exposure_profile": "enterprise",               # PRD-284 US-301: honest enterprise exposure
        "module_entitlement": "default",                # PRD-288 §9.5: core's default, or a registered provider
        "all_workspaces_admin": False,                  # PRD-288 US-105: Workspace Admin stays the hosted console
        "page_changes_need_approval": True,             # PRD-288 D42: another manager approves a page's version
        "optional_setup_in_attention": False,           # #1823: optional web search / Expo push stay off sidebar badges
        "workspace_import": True,                       # PRD-273 §8-Q8: self-hosted installs accept workspace imports
        "allows_public_package_registries": False,      # PRD-321 D4: enterprise uses operator-configured mirrors only
        "pdlc_default_approval_policy": "separate",     # PRD-321 D3: separate on enterprise, flexible elsewhere
        "independent_approval_lock": "production_and_sensitive",  # Track A Layer 1: default lock for prod/sensitive steps
        "independent_approval_lock_by_setting": True,   # Track A Layer 1: ENTERPRISE_LOCK_INDEPENDENT_APPROVAL
        "enforces_write_account_approval": True,        # Track D: write_approved bindings require approval on enterprise
    },
}

# Each capability against the comparison its call sites made before they moved. A
# capability that is True on local is ``AUTH_EDITION == "local"``; one True on saas is
# ``AUTH_EDITION == "saas"``. The enum-valued ones are checked by the truth table alone.
LOCAL_TRUE = (
    "anonymous_operator", "profile_editable", "device_pairing", "session_mode",
    "calls_theme_revocations", "calls_cloud_sync", "calls_cloud_items", "push_needs_consent", "operator_is_user",
    "seeds_first_run_content", "generates_first_run_credential_key",
    "chat_seeds_user_name", "live_agent_named_apart", "allows_coding_sandboxes", "workspace_import",
)
SAAS_TRUE = (
    "multi_person", "billing", "hosts_automatos_cloud", "guards_user_endpoints",
    "last_workspace_purge_deletes_person", "agent_http_verifies_tls", "all_workspaces_admin",
)
# Capabilities no comparison ever made: new with enterprise, so off in local and saas (PRD-277
# Wave 3 sessions, US-704's settings, D-12's agent host list, US-601's pairing setting, US-602's one
# public address, PRD-278 D-6's verified database connection, US-601's device token maximum age, PRD-288
# D42's approval of a page's version). Each is False on both, so neither edition's behaviour moves.
ENTERPRISE_ONLY = ("issues_sessions", "hosted_services_by_setting", "agent_http_own_hosts_only",
                   "device_pairing_by_setting", "api_on_public_address", "requires_verified_database_tls",
                   "device_tokens_age_out", "page_changes_need_approval",
                   "independent_approval_lock_by_setting", "enforces_write_account_approval")
# Capabilities True on both local and saas, off by default in enterprise (PRD-295 D1).
NON_ENTERPRISE_TRUE = (
    "calls_composio",
    "partner_writes",
    "core_pr_merge",
    "allows_autonomous_webhook_triggers",
    "allows_internal_alert_triggers",
    "optional_setup_in_attention",
    "allows_public_package_registries",
    "allows_byo_sandboxes",
    "allows_remote_cli_host",
)


@pytest.mark.parametrize("edition", ["local", "saas", "enterprise"])
def test_every_capability_is_pinned(edition):
    assert dataclasses.asdict(capabilities_for(edition)) == TRUTH_TABLE[edition]


def test_enterprise_never_has_the_operator_and_never_bills():
    """The two answers §5.1 marks "never": no anonymous operator, no billing (FR-3, FR-24)."""
    caps = capabilities_for("enterprise")
    assert caps.anonymous_operator is False and caps.billing is False
    assert caps.last_workspace_purge_deletes_person is False


def test_the_boolean_lists_cover_every_boolean_capability():
    booleans = {f.name for f in dataclasses.fields(EditionCapabilities) if f.type in (bool, "bool")}
    sets = (set(LOCAL_TRUE), set(SAAS_TRUE), set(ENTERPRISE_ONLY), set(NON_ENTERPRISE_TRUE))
    assert booleans == set().union(*sets)
    for i, left in enumerate(sets):
        for right in sets[i + 1:]:
            assert not (left & right)


def test_exactly_local_saas_and_enterprise_have_rows():
    assert KNOWN_EDITIONS == ("local", "saas", "enterprise")
    assert set(CAPABILITIES) == set(TRUTH_TABLE)


def test_config_accepts_exactly_the_editions_with_rows():
    """config.py's class body cannot import this module, so it names the editions itself."""
    source = (Path(__file__).resolve().parents[1] / "config.py").read_text(encoding="utf-8")
    accepted = '_AUTH_EDITION_RAW in ("' + '", "'.join(KNOWN_EDITIONS) + '")'
    assert accepted in source


@pytest.mark.parametrize("edition", ["enterprize", "oidc", "", "LOCAL", " saas", " enterprise", None])
def test_an_edition_with_no_row_is_refused(edition):
    with pytest.raises(UnknownEdition):
        capabilities_for(edition)


def test_an_unknown_edition_is_a_value_error():
    assert issubclass(UnknownEdition, ValueError)


@pytest.mark.parametrize("edition", ["local", "saas", "enterprise"])
def test_current_follows_the_configured_edition(monkeypatch, edition):
    from config import config

    monkeypatch.setattr(config, "AUTH_EDITION", edition)
    assert editions.current() == capabilities_for(edition)


@pytest.mark.parametrize("value, edition", [
    ("LOCAL", "local"), (" local ", "local"), ("Saas", "saas"), (" Enterprise ", "enterprise"),
    ("enterprize", "saas"), ("something-else", "saas"), ("", "saas"), (None, "saas"),
])
def test_current_reads_an_unknown_or_unfolded_value_as_config_does(monkeypatch, value, edition):
    from config import config

    monkeypatch.setattr(config, "AUTH_EDITION", value)
    assert editions.current() == capabilities_for(edition)
    assert editions.current_name() == edition


@pytest.mark.parametrize("edition", ["local", "saas", "enterprise"])
def test_current_name_reports_the_configured_edition(monkeypatch, edition):
    """The R rows (profile, /health, discovery, providers, export, traces) report this name."""
    from config import config

    monkeypatch.setattr(config, "AUTH_EDITION", edition)
    assert editions.current_name() == edition


@pytest.mark.parametrize("edition", ["local", "saas"])
def test_capabilities_match_todays_edition_comparisons(monkeypatch, edition):
    from config import config

    monkeypatch.setattr(config, "AUTH_EDITION", edition)
    caps = editions.current()
    for name in LOCAL_TRUE:
        assert getattr(caps, name) is (config.AUTH_EDITION == "local"), name
    for name in SAAS_TRUE:
        assert getattr(caps, name) is (config.AUTH_EDITION == "saas"), name
    for name in ENTERPRISE_ONLY:
        assert getattr(caps, name) is False, name
    for name in NON_ENTERPRISE_TRUE:
        assert getattr(caps, name) is True, name


def test_only_enterprise_issues_sessions():
    """PRD-277 US-301: the session lane exists in enterprise alone."""
    assert [name for name in KNOWN_EDITIONS if capabilities_for(name).issues_sessions] == ["enterprise"]


def test_the_configured_edition_always_has_a_row():
    from config import config

    assert config.AUTH_EDITION in KNOWN_EDITIONS


def test_capabilities_cannot_be_changed():
    caps = capabilities_for("local")
    with pytest.raises(dataclasses.FrozenInstanceError):
        caps.billing = True  # type: ignore[misc]
    with pytest.raises(TypeError):
        CAPABILITIES["enterprise"] = caps  # type: ignore[index]


def test_importing_the_module_reads_no_config():
    """config.py must be able to import the table while it is being built."""
    tree = ast.parse(Path(editions.__file__).read_text(encoding="utf-8"))
    top_level = [node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))]
    imported = {alias.name for node in top_level if isinstance(node, ast.Import) for alias in node.names}
    imported |= {node.module for node in top_level if isinstance(node, ast.ImportFrom)}
    assert "config" not in imported
