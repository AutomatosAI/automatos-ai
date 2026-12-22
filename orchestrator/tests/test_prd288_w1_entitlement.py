"""PRD-288 Wave 1 (§9.5, US-101, D18): the one question, may this workspace use this module?

* Core's default: a module made only of data parts is allowed; one with a service or built-in part
  is not, with the reason.
* The hosted edition (``module_entitlement`` is ``plan``): a plan with a list of module ids allows those
  and no other, and an empty list allows none; only a plan with no list gives the default. Other
  editions never read the plan.
* A registered provider answers first: allowed, not allowed with its reason, read-only. A provider
  that fails is a refusal with a reason. A second provider, and one registered after start-up, are
  errors; start-up closes registration, and so does the first question.
* ``plan_modules`` reads a tier's ``modules`` list; no tier in ``config.PLAN_TIERS`` carries one.

Real Postgres (the workspace's plan), in a transaction rolled back at the end.
"""
from __future__ import annotations

import asyncio
from dataclasses import replace

import pytest
from sqlalchemy import text

import config as config_module
from config import config
from core import editions
from core.auth.sign_in_methods import AlreadyRegistered, RegistrationClosed
from services import plan_tiers
from services.module_host import entitlement
from services.module_host.entitlement import Answer, ProviderRegistry, may_use
from services.module_host.manifest import parse_manifest
from tests import helpers_prd288_w1_modules as h

DATA_ONLY = h.manifest(h.module_id())
WITH_SERVICE = h.manifest(h.module_id(), parts=[h.data_part("records", h.RECORDS), h.service_part()])
WITH_BUILT_IN = h.manifest(h.module_id(), parts=[h.data_part("records", h.RECORDS), h.built_in_part()])


@pytest.fixture
def db(test_engine):
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()


@pytest.fixture
def registry(monkeypatch):
    """A registry of this test's own, so no test closes or fills the process's."""
    fresh = ProviderRegistry()
    monkeypatch.setattr(entitlement, "REGISTRY", fresh)
    return fresh


@pytest.fixture
def ws(db, registry):
    return h.workspace(db)


def _on_plan(db, ws, plan: str) -> None:
    db.execute(text("UPDATE workspaces SET plan = :plan WHERE id = CAST(:ws AS uuid)"), {"plan": plan, "ws": str(ws)})
    db.commit()


def _tiers(monkeypatch, **modules_by_plan) -> None:
    tiers = {"basic": {"display_name": "Own keys"}, "pro": {"display_name": "Pro"}}
    for plan, listed in modules_by_plan.items():
        tiers[plan] = {**tiers.get(plan, {}), "modules": listed}
    monkeypatch.setattr(config_module, "PLAN_TIERS", tiers)


# --------------------------------------------------------------------------- core's default


@pytest.mark.parametrize("edition", ["local", "enterprise"])
def test_the_default_allows_a_module_made_only_of_data_parts(db, ws, monkeypatch, edition):
    monkeypatch.setattr(config, "AUTH_EDITION", edition)
    assert may_use(db, ws, parse_manifest(DATA_ONLY)) == Answer(
        allowed=True, read_only=False, reason=None, basis=entitlement.BASIS_DATA_ONLY)


@pytest.mark.parametrize("raw", [WITH_SERVICE, WITH_BUILT_IN])
def test_the_default_refuses_any_other_and_says_why(db, ws, monkeypatch, raw):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    answer = may_use(db, ws, parse_manifest(raw))
    assert (answer.allowed, answer.read_only, answer.reason) == (False, False, entitlement.DEFAULT_REFUSED)


# --------------------------------------------------------------------------- the plan (hosted)


def test_a_plan_that_lists_modules_allows_those_and_no_other(db, ws, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    listed = parse_manifest(WITH_SERVICE)
    _tiers(monkeypatch, pro=[listed.id])
    _on_plan(db, ws, "pro")

    # the plan decides, a service part and all
    assert may_use(db, ws, listed) == Answer(allowed=True, basis=entitlement.BASIS_PLAN)
    refused = may_use(db, ws, parse_manifest(DATA_ONLY))
    assert (refused.allowed, refused.reason) == (False, entitlement.PLAN_REFUSED)


@pytest.mark.parametrize("listed", [None, "acme.one"])
def test_a_plan_with_no_list_gives_the_default(db, ws, monkeypatch, listed):
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    _tiers(monkeypatch, **({} if listed is None else {"pro": listed}))
    _on_plan(db, ws, "pro")

    assert may_use(db, ws, parse_manifest(DATA_ONLY)).allowed is True
    assert may_use(db, ws, parse_manifest(WITH_SERVICE)).reason == entitlement.DEFAULT_REFUSED


@pytest.mark.parametrize("listed", [[], ["", 7]])
def test_a_plan_with_an_empty_list_allows_no_module(db, ws, monkeypatch, listed):
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    _tiers(monkeypatch, pro=listed)
    _on_plan(db, ws, "pro")

    for raw in (DATA_ONLY, WITH_SERVICE):
        refused = may_use(db, ws, parse_manifest(raw))
        assert (refused.allowed, refused.reason) == (False, entitlement.PLAN_REFUSED)


def test_outside_the_hosted_edition_the_plan_is_never_read(db, ws, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    _tiers(monkeypatch, pro=["acme.someone-else"])
    _on_plan(db, ws, "pro")
    assert may_use(db, ws, parse_manifest(DATA_ONLY)).allowed is True


def test_the_capability_is_how_the_edition_is_asked():
    assert editions.capabilities_for("saas").module_entitlement == editions.MODULE_ENTITLEMENT_PLAN
    for edition in ("local", "enterprise"):
        assert editions.capabilities_for(edition).module_entitlement == editions.MODULE_ENTITLEMENT_DEFAULT


def test_plan_modules_reads_a_tiers_list_and_nothing_else():
    tiers = {"basic": {}, "pro": {"modules": ["acme.one", "", 7, "acme.two"]}, "business": {"modules": "acme.one"}}
    assert plan_tiers.plan_modules("pro", tiers) == ("acme.one", "acme.two")
    assert plan_tiers.plan_modules("business", tiers) is None  # not a list
    assert plan_tiers.plan_modules("basic", tiers) is None
    assert plan_tiers.plan_modules("empty", {"empty": {"modules": []}}) == ()  # a list: it allows none
    assert plan_tiers.plan_modules("unknown", {"basic": {"modules": ["acme.one"]}}) == ("acme.one",)  # entry tier


def test_no_plan_lists_a_module_in_wave_1():
    assert all("modules" not in tier for tier in config_module.PLAN_TIERS.values())
    assert all(plan_tiers.plan_modules(plan) is None for plan in config_module.PLAN_TIERS)


# --------------------------------------------------------------------------- a registered provider


@pytest.mark.parametrize("answer", [
    Answer(allowed=True),
    Answer(allowed=False, reason="Your contract does not include this module."),
    Answer(allowed=True, read_only=True, reason="Your contract has ended: reads and export still work."),
])
def test_a_registered_provider_answers_first(db, ws, registry, monkeypatch, answer):
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    _tiers(monkeypatch, pro=[])
    asked = []
    registry.register_provider("contract", lambda session, workspace_id, manifest: asked.append(manifest.id) or answer)

    expected = replace(answer, basis=entitlement.BASIS_PROVIDER if answer.allowed else None)
    assert may_use(db, ws, parse_manifest(WITH_SERVICE)) == expected
    assert asked == [WITH_SERVICE["module"]["id"]]


def test_a_provider_that_fails_is_a_refusal_with_a_reason(db, ws, registry):
    def broken(session, workspace_id, manifest):
        raise RuntimeError("the licence server is down")

    registry.register_provider("contract", broken)
    answer = may_use(db, ws, parse_manifest(DATA_ONLY))
    assert (answer.allowed, answer.reason) == (False, entitlement.PROVIDER_FAILED)


def test_a_provider_that_answers_something_else_is_a_refusal(db, ws, registry):
    registry.register_provider("contract", lambda session, workspace_id, manifest: True)
    assert may_use(db, ws, parse_manifest(DATA_ONLY)).reason == entitlement.PROVIDER_FAILED


def test_a_second_provider_is_an_error(registry):
    registry.register_provider("contract", lambda *args: Answer(allowed=True))
    with pytest.raises(AlreadyRegistered):
        registry.register_provider("another", lambda *args: Answer(allowed=True))


def test_registering_after_close_is_an_error_and_the_first_question_closes_it(db, ws, registry):
    may_use(db, ws, parse_manifest(DATA_ONLY))
    assert registry.closed
    with pytest.raises(RegistrationClosed):
        entitlement.register_provider("late", lambda *args: Answer(allowed=True))


def test_start_up_closes_registration(monkeypatch, registry):
    from core.auth import sign_in_start_up
    from core.auth.oidc_sign_in import OidcSignIn
    from core.auth.sign_in_methods import SignInRegistry
    from core.models.bootstrap import BootstrapReport

    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(sign_in_start_up, "REGISTRY", SignInRegistry({"oidc": OidcSignIn()}))
    assert not registry.closed

    asyncio.run(sign_in_start_up.finish_sign_in_start_up(BootstrapReport()))

    assert registry.closed
