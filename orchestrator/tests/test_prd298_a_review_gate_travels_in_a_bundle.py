"""PRD-298 §6: a Playbook step's review gate travels in a Marketplace bundle.

The bundle format (``services/marketplace_bundles/schema.py``, still schema 1) takes ``review_gate`` as an
optional step key: an object of ``send_back_to`` (an earlier step's order, a whole number with an order's
bounds) and, optionally, ``max_loops`` (a whole number from 1 to 5). Proven here, on the PRD-270 corpus
(``tests/fixtures/marketplace_bundles/``) and its helpers:

* the format takes a step with a gate, with and without ``max_loops``, and refuses a key inside the gate it does
  not list (``unknown-key``), a gate with no ``send_back_to``, ``max_loops`` of 0 or 6, a non-integer or a
  boolean, a ``send_back_to`` that is not a whole number, and a gate that is not an object;
* the format's gate names and loop bounds are core's (``core/playbook_review_gate.py``), which the format's
  package cannot import, and both refuse the same ``max_loops`` values, so the two cannot drift;
* the export (``export_playbooks.playbook_body``, the builder the Cloud export and the workspace move share)
  carries a stored gate unchanged, never writes ``review_gate`` for a step that has none (or a null one), and
  the bundle it makes passes the validator;
* the import (``import_playbooks``) stores the gate on its step, and a bundle whose gate names a step that does
  not run before it is refused with the model check's reason and writes nothing (on Postgres, rolled back);
* the install preview (``disclosure.step_of``) shows a step's gate as the run reads it, ``reviewGate``
  {sendBackTo, maxLoops} (2 loops when the gate names none), and no ``reviewGate`` key on a step that runs none
  (no gate, a null one, one that names no step, or a document step).
"""
from __future__ import annotations

import copy
import logging
import uuid
from types import SimpleNamespace as NS
from typing import Any, Dict, List

import pytest

from core import playbook_review_gate as core_gate
from core.models.core import WorkflowTemplate
from services.marketplace_bundles import schema
from services.marketplace_bundles.canonical import revision_of
from services.marketplace_bundles.disclosure import step_of
from services.marketplace_bundles.export_playbooks import playbook_body
from services.marketplace_bundles.import_playbooks import (
    playbook_fields, resolved_parts, template_id_of, upsert_playbook, validation_problem,
)
from services.marketplace_bundles.resolve import LocalAgent
from services.marketplace_bundles.validate import validate_bundle
from services.marketplace_cloud.pull import NEW, REFUSED
from tests.test_prd270w2_bundle_format import _code, _fixture
from tests.test_prd270w2_import_items import _mapping, _playbook_bundle
from tests.test_prd270w2_import_items import db, engine  # noqa: F401  (the item pass tests' rolled-back session)

GATE = {"send_back_to": 1, "max_loops": 2}
# The corpus Playbook's steps: gather (order 1, agent), render (2, document), edit (3, agent, retry),
# review (4, agent, skip). A gate on edit can send the work back to gather; a gate on gather has nothing before it.
GATED = 2
GATHER = 0
LATER_ORDER = 3
PUBLISHER = "Test Publisher"
LOCAL_VERSION = "1.0.0+000000000000"
IMPORT_LOGGER = "services.marketplace_bundles.import_playbooks"
NAMED_AGENTS = {"a1": {"name": "Test Writer"}, "a2": {"name": "Test Editor"}, "a3": {"name": "Test Reviewer"}}
HELPER = LocalAgent(101, "Test Helper")


def _gated(gate: Any, place: int = GATED) -> Dict[str, Any]:
    """The corpus Playbook bundle with ``gate`` as the ``review_gate`` of its step at ``place``."""
    document = _fixture("playbook")
    document["playbook"]["steps"][place]["review_gate"] = gate
    return document


def _gated_steps(gate: Any, place: int = GATED) -> List[Dict[str, Any]]:
    return _gated(gate, place)["playbook"]["steps"]


# --------------------------------------------------------------------------- the format


@pytest.mark.parametrize("gate", [GATE, {"send_back_to": 1}], ids=["with max_loops", "without max_loops"])
def test_the_format_takes_a_step_with_a_gate(gate):
    document = _gated(copy.deepcopy(gate))
    assert validate_bundle(document) is document
    assert document["playbook"]["steps"][GATED]["review_gate"] == gate


@pytest.mark.parametrize("gate, code", [
    ({"send_back_to": 1, "rounds": 3}, "unknown-key"),
    ({"max_loops": 2}, "schema"),
    ({"send_back_to": 1, "max_loops": 0}, "schema"),
    ({"send_back_to": 1, "max_loops": 6}, "too-long"),
    ({"send_back_to": 1, "max_loops": 2.5}, "type"),
    ({"send_back_to": 1, "max_loops": "2"}, "type"),
    ({"send_back_to": 1, "max_loops": True}, "type"),
    ({"send_back_to": 1.5}, "type"),
    ({"send_back_to": "1"}, "type"),
    ({"send_back_to": True}, "type"),
    ({"send_back_to": -1}, "schema"),
    (None, "type"),
    ([1, 2], "type"),
], ids=["an unlisted key", "no send_back_to", "max_loops 0", "max_loops 6", "max_loops a float",
        "max_loops text", "max_loops a boolean", "send_back_to a float", "send_back_to text",
        "send_back_to a boolean", "send_back_to negative", "a null gate", "a list"])
def test_the_format_refuses_a_gate_that_is_not_its_shape(gate, code):
    assert _code(_gated(gate)) == code


def test_the_formats_gate_names_and_bounds_are_cores():
    spec = schema.STEP_SPEC["fields"][schema.REVIEW_GATE_KEY]
    loops = spec["fields"][core_gate.MAX_LOOPS]
    order = schema.STEP_SPEC["fields"]["order"]
    send_back_to = spec["fields"][core_gate.SEND_BACK_TO]
    assert schema.REVIEW_GATE_KEY == core_gate.REVIEW_GATE_KEY and schema.REVIEW_GATE_KEY in schema.STEP_KEYS
    assert (schema.REVIEW_GATE_SEND_BACK_TO, schema.REVIEW_GATE_MAX_LOOPS) == (core_gate.SEND_BACK_TO,
                                                                                core_gate.MAX_LOOPS)
    assert frozenset(spec["fields"]) == core_gate.GATE_FIELDS
    assert spec["required"] == frozenset({core_gate.SEND_BACK_TO})
    assert (schema.REVIEW_LOOPS_MIN, schema.REVIEW_LOOPS_MAX) == (core_gate.MIN_LOOPS, core_gate.MAX_LOOPS_CAP)
    assert (loops["min"], loops["max"], loops["integer"]) == (core_gate.MIN_LOOPS, core_gate.MAX_LOOPS_CAP, True)
    assert (send_back_to["min"], send_back_to["max"], send_back_to["integer"]) == (order["min"], order["max"], True)
    assert schema.BUNDLE_SCHEMA == 1


@pytest.mark.parametrize("loops", [-1, 0, 1, 2, 3, 4, 5, 6, 2.5, True, "3"])
def test_the_format_and_core_refuse_the_same_max_loops(loops):
    gate = {"send_back_to": 1, "max_loops": loops}
    stored = [
        {"step_id": "draft", "order": 1, "agent_id": 1, "prompt_template": "Draft it."},
        {"step_id": "check", "order": 2, "agent_id": 2, "prompt_template": "Check it.", "review_gate": gate},
    ]
    core_takes = core_gate.review_gate_problem(stored) is None
    assert (_code(_gated(dict(gate))) is None) == core_takes


# --------------------------------------------------------------------------- the export


def _stored_row(steps: List[Dict[str, Any]]) -> NS:
    """A stored Playbook as the export reads it (export_playbooks.PLAYBOOK_BUNDLE_COLUMNS' step-side columns)."""
    return NS(steps=steps, inputs={}, outputs={}, execution_config={}, required_tools=[])


def _stored_steps(review_keys: Dict[str, Any]) -> List[Dict[str, Any]]:
    """A draft step, then a review step with ``review_keys`` added (its gate, a null gate, or nothing)."""
    return [
        {"step_id": "draft", "order": 1, "agent_id": 7, "agent_name": "Test Writer", "prompt_template": "Draft it.",
         "error_handling": "stop"},
        {"step_id": "review", "order": 2, "agent_id": 8, "agent_name": "Test Reviewer",
         "prompt_template": "Review the draft.", "error_handling": "stop", **review_keys},
    ]


def test_a_stored_gate_exports_unchanged_and_the_bundle_validates():
    stored = _stored_steps({"review_gate": {"send_back_to": 1, "max_loops": 3}})
    body = playbook_body(_stored_row(stored), {})
    draft, review = body["steps"]
    assert review["review_gate"] == {"send_back_to": 1, "max_loops": 3}
    assert review["review_gate"] is not stored[1]["review_gate"]  # a copy: the row's step is untouched
    assert "review_gate" not in draft
    bundle = {**_fixture("playbook"), "playbook": body}
    assert validate_bundle(bundle) is bundle


@pytest.mark.parametrize("review_keys", [{}, {"review_gate": None}], ids=["no gate", "a null gate"])
def test_a_step_without_a_gate_exports_no_gate_key(review_keys):
    body = playbook_body(_stored_row(_stored_steps(review_keys)), {})
    assert all("review_gate" not in step for step in body["steps"])
    bundle = {**_fixture("playbook"), "playbook": body}
    assert validate_bundle(bundle) is bundle


# --------------------------------------------------------------------------- the import


def _parts(document: Dict[str, Any]):
    """The bundle's steps as the import stores them, every agent found (no database read)."""
    return resolved_parts(None, document["playbook"], find_agent=lambda _db, _ref: HELPER)


def test_the_import_stores_the_gate_and_the_models_check_takes_it():
    document = _gated(copy.deepcopy(GATE))
    parts = _parts(document)
    assert parts.steps[GATED]["review_gate"] == GATE
    assert parts.steps[GATED]["agent_id"] == HELPER.id and "agent" not in parts.steps[GATED]
    assert all("review_gate" not in step for place, step in enumerate(parts.steps) if place != GATED)
    assert validation_problem(playbook_fields(document, LOCAL_VERSION, PUBLISHER, parts)) is None


def test_the_models_check_refuses_a_gate_naming_no_earlier_step():
    document = _gated({"send_back_to": LATER_ORDER}, place=GATHER)
    assert validate_bundle(document) is document  # the format checks the shape only
    problem = validation_problem(playbook_fields(document, LOCAL_VERSION, PUBLISHER, _parts(document)))
    assert problem == (f"Step 1's review_gate: send_back_to {LATER_ORDER} names this step or a later one; "
                       "it must name an earlier step.")


def test_a_synced_playbook_keeps_its_gate(db):  # noqa: F811  (the imported fixture)
    bundle = _playbook_bundle(uuid.uuid4().hex[:10], NAMED_AGENTS, steps=_gated_steps(copy.deepcopy(GATE)))

    outcome, row = upsert_playbook(db, bundle, revision_of(bundle), PUBLISHER)

    assert outcome == NEW and row.steps[GATED]["review_gate"] == GATE
    assert _mapping(db, bundle).recipe_id == row.id


def test_a_gate_naming_no_earlier_step_is_refused_and_writes_nothing(db, caplog):  # noqa: F811
    steps = _gated_steps({"send_back_to": LATER_ORDER}, place=GATHER)
    bundle = _playbook_bundle(uuid.uuid4().hex[:10], NAMED_AGENTS, steps=steps)

    with caplog.at_level(logging.WARNING, logger=IMPORT_LOGGER):
        outcome, row = upsert_playbook(db, bundle, revision_of(bundle), PUBLISHER)

    assert (outcome, row) == (REFUSED, None)
    assert _mapping(db, bundle) is None
    held = db.query(WorkflowTemplate.id).filter(WorkflowTemplate.template_id == template_id_of(bundle["externalId"]))
    assert held.count() == 0
    refusals = [record.getMessage() for record in caplog.records if record.name == IMPORT_LOGGER]
    assert any("review_gate" in message and "names this step or a later one" in message for message in refusals)


# --------------------------------------------------------------------------- the install preview


def _review_step(extra: Dict[str, Any]) -> Dict[str, Any]:
    """A stored review step with ``extra`` added (its gate, a type, or nothing)."""
    return {"step_id": "review", "order": 2, "agent_name": "Test Reviewer", "prompt_template": "Review the draft.",
            **extra}


def test_the_install_preview_shows_a_steps_gate():
    step = _review_step({"review_gate": {"send_back_to": 1, "max_loops": 3}})
    assert step_of(step) == {
        "order": 2, "helper": "Test Reviewer", "needsHelper": False, "prompt": "Review the draft.",
        "reviewGate": {"sendBackTo": 1, "maxLoops": 3},
    }
    assert step["review_gate"] == {"send_back_to": 1, "max_loops": 3}  # the stored step is untouched


def test_the_install_preview_shows_the_runs_default_loops():
    shown = step_of(_review_step({"review_gate": {"send_back_to": 1}}))
    assert core_gate.DEFAULT_MAX_LOOPS == 2
    assert shown["reviewGate"] == {"sendBackTo": 1, "maxLoops": 2}


@pytest.mark.parametrize("extra", [
    {},
    {"review_gate": None},
    {"type": "generate_document", "review_gate": {"send_back_to": 1, "max_loops": 3}},
    {"review_gate": {"max_loops": 2}},
    {"review_gate": {"send_back_to": "1"}},
], ids=["no gate", "a null gate", "a document step", "a gate naming no step", "a gate naming text"])
def test_the_install_preview_shows_no_gate_for_a_step_that_runs_none(extra):
    assert "reviewGate" not in step_of(_review_step(extra))


@pytest.mark.parametrize("stored, shown", [(9, 5), (0, 1), ("x", 2)], ids=["over the cap", "under one", "not a number"])
def test_the_install_preview_shows_the_loops_a_run_would_allow(stored, shown):
    gate = step_of(_review_step({"review_gate": {"send_back_to": 1, "max_loops": stored}}))["reviewGate"]
    assert (core_gate.MIN_LOOPS, core_gate.MAX_LOOPS_CAP, core_gate.DEFAULT_MAX_LOOPS) == (1, 5, 2)
    assert gate == {"sendBackTo": 1, "maxLoops": shown}
