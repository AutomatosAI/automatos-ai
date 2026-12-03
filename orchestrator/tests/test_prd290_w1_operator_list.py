"""PRD-290 Wave 1 (§5.1, US-101, D1): the operator's list, ``MODULES_ALLOWED``.

* A module with a service or built-in part is refused by core's default, and allowed when the operator's
  list names it; the answer says why (``basis`` ``operator``). A module made only of data parts is allowed
  with ``basis`` ``data_only``.
* An entry that is not a module id is ignored, with one warning naming it; the valid entries still count.
* The order holds: a registered provider answers first, and a hosted plan with a list answers alone,
  even when the operator's list names the module. A plan with no list gives core's default, widened.
* The module's state and its row (``GET /api/modules``) carry the basis.

Real Postgres (the workspace's plan and the packages), in a transaction rolled back at the end.
"""
from __future__ import annotations

import logging
import os

import pytest
from sqlalchemy import text

import config as config_module
from config import config
from services.module_host import entitlement, states
from services.module_host.entitlement import Answer, ProviderRegistry, may_use
from services.module_host.manifest import parse_manifest
from services.module_host.packages import Actor, PackageRequest, add_package
from services.module_host.rows import module_row
from services.module_host.states import state_of
from tests import helpers_prd288_w1_modules as h

SETTING = "MODULES_ALLOWED"
NOT_AN_ID = "Not An Id"


def _with_service():
    return h.manifest(h.module_id(), parts=[h.data_part("records", h.RECORDS), h.service_part()])


def _with_built_in():
    return h.manifest(h.module_id(), parts=[h.data_part("records", h.RECORDS), h.built_in_part()])


@pytest.fixture
def db(test_engine, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "AUTOMATOS_VERSION", "dev")
    entitlement._valid_ids.cache_clear()
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()
    entitlement._valid_ids.cache_clear()


@pytest.fixture
def registry(monkeypatch):
    """A registry of this test's own, so no test closes or fills the process's."""
    fresh = ProviderRegistry()
    monkeypatch.setattr(entitlement, "REGISTRY", fresh)
    return fresh


@pytest.fixture
def ws(db, registry):
    return h.workspace(db)


def _operator_allows(monkeypatch, *module_ids: str) -> None:
    monkeypatch.setattr(config, SETTING, tuple(module_ids))


def _on_plan(db, ws, plan: str) -> None:
    db.execute(text("UPDATE workspaces SET plan = :plan WHERE id = CAST(:ws AS uuid)"), {"plan": plan, "ws": str(ws)})
    db.commit()


def _tiers(monkeypatch, **modules_by_plan) -> None:
    tiers = {"basic": {"display_name": "Own keys"}, "pro": {"display_name": "Pro"}}
    for plan, listed in modules_by_plan.items():
        tiers[plan] = {**tiers.get(plan, {}), "modules": listed}
    monkeypatch.setattr(config_module, "PLAN_TIERS", tiers)


# --------------------------------------------------------------------------- the setting


def test_the_setting_is_empty_by_default():
    assert SETTING not in os.environ
    assert config.MODULES_ALLOWED == ()


# --------------------------------------------------------------------------- core's default, widened


@pytest.mark.parametrize("make", [_with_service, _with_built_in])
def test_a_module_with_a_program_is_refused_by_default_and_allowed_when_named(db, ws, monkeypatch, make):
    manifest = parse_manifest(make())
    _operator_allows(monkeypatch)
    refused = may_use(db, ws, manifest)
    assert (refused.allowed, refused.reason, refused.basis) == (False, entitlement.DEFAULT_REFUSED, None)

    _operator_allows(monkeypatch, manifest.id)
    assert may_use(db, ws, manifest) == Answer(allowed=True, basis=entitlement.BASIS_OPERATOR)


def test_the_list_allows_only_the_modules_it_names(db, ws, monkeypatch):
    named, other = parse_manifest(_with_service()), parse_manifest(_with_service())
    _operator_allows(monkeypatch, named.id)
    assert may_use(db, ws, named).allowed is True
    assert may_use(db, ws, other).reason == entitlement.DEFAULT_REFUSED


def test_a_module_made_only_of_data_parts_says_so(db, ws, monkeypatch):
    data_only = parse_manifest(h.manifest(h.module_id()))
    _operator_allows(monkeypatch, data_only.id)
    assert may_use(db, ws, data_only) == Answer(allowed=True, basis=entitlement.BASIS_DATA_ONLY)


def test_an_entry_that_is_not_a_module_id_is_ignored_with_one_warning(db, ws, monkeypatch, caplog):
    manifest = parse_manifest(_with_service())
    _operator_allows(monkeypatch, NOT_AN_ID, manifest.id)

    with caplog.at_level(logging.WARNING, logger=entitlement.logger.name):
        assert may_use(db, ws, manifest).basis == entitlement.BASIS_OPERATOR
        assert may_use(db, ws, manifest).basis == entitlement.BASIS_OPERATOR

    warned = [record for record in caplog.records if NOT_AN_ID in record.getMessage()]
    assert len(warned) == 1 and SETTING in warned[0].getMessage()
    assert entitlement.operator_allowed() == frozenset({manifest.id})


# --------------------------------------------------------------------------- the order holds


@pytest.mark.parametrize("answer", [
    Answer(allowed=False, reason="Your contract does not include this module."),
    Answer(allowed=True, read_only=True, reason="Your contract has ended: reads and export still work."),
])
def test_a_registered_provider_still_answers_first(db, ws, registry, monkeypatch, answer):
    manifest = parse_manifest(_with_service())
    _operator_allows(monkeypatch, manifest.id)
    registry.register_provider("contract", lambda session, workspace_id, asked: answer)

    got = may_use(db, ws, manifest)
    assert (got.allowed, got.read_only, got.reason) == (answer.allowed, answer.read_only, answer.reason)
    assert got.basis == (entitlement.BASIS_PROVIDER if answer.allowed else None)


def test_a_plan_with_a_list_still_answers_alone(db, ws, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    manifest, listed = parse_manifest(_with_service()), parse_manifest(_with_service())
    _operator_allows(monkeypatch, manifest.id, listed.id)
    _tiers(monkeypatch, pro=[listed.id])
    _on_plan(db, ws, "pro")

    refused = may_use(db, ws, manifest)
    assert (refused.allowed, refused.reason) == (False, entitlement.PLAN_REFUSED)
    assert may_use(db, ws, listed) == Answer(allowed=True, basis=entitlement.BASIS_PLAN)


def test_a_plan_with_no_list_gives_the_widened_default(db, ws, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    manifest = parse_manifest(_with_service())
    _operator_allows(monkeypatch, manifest.id)
    _tiers(monkeypatch)
    _on_plan(db, ws, "pro")

    assert may_use(db, ws, manifest) == Answer(allowed=True, basis=entitlement.BASIS_OPERATOR)


# --------------------------------------------------------------------------- the state and the row


def _service_package(db, ws):
    raw = _with_service()
    request = PackageRequest(module_id=raw["module"]["id"], manifest=raw, files=h.files_of(raw, h.ALL_TEXTS),
                             services_confirmed=True)
    return add_package(db, request, Actor(workspace_id=ws, user_id=None))


def test_the_state_and_the_row_carry_why_the_module_is_allowed(db, ws, monkeypatch):
    package = _service_package(db, ws)
    _operator_allows(monkeypatch)
    db.expire_all()
    before = state_of(db, ws, package)
    assert before.state == states.NOT_ALLOWED and before.allowed.basis is None

    _operator_allows(monkeypatch, package.module_id)
    db.expire_all()
    state = state_of(db, ws, package)
    assert state.state != states.NOT_ALLOWED
    assert state.allowed.as_dict() == {"value": True, "reason": None, "basis": entitlement.BASIS_OPERATOR}
    assert module_row(db, h.operator(db, ws), state)["allowed"]["basis"] == entitlement.BASIS_OPERATOR
