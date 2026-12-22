"""PRD-290 US-204: a field's ``written_by`` and ``default``, and the ``maker`` field type, read from a records file.

* The document reads whole: ``written_by`` ``module``, each default in its stored form (a datetime in UTC), and a
  ``maker`` field.
* Each rule refuses the package (``ManifestRefused("records")``), naming the file and the field: a default that does
  not fit its field, a null default, a field that is required and ``written_by`` the module with no default, any
  other ``written_by`` value, and a ``maker`` field that is required, ``written_by`` or has a default. An action may
  set a ``written_by`` field and never a ``maker`` field.
* Adding a package runs the same check: a bad default refuses it there.
* The pure store rules: a maker value fits only as core writes it.
"""
from __future__ import annotations

import pytest

from config import config
from services.module_host.errors import ManifestRefused
from services.module_host.records import declared as declared_module
from services.module_host.records.fields import Unfit, fits, stored_value
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd288_w3_records as r
from tests import helpers_prd288_w3_records_http as rh
from tests import helpers_prd290_w2_makers as m

FILE = r.RECORDS_FILE


@pytest.fixture(autouse=True)
def fresh_cache():
    declared_module.clear_cache()
    yield
    declared_module.clear_cache()


def _changed(change) -> dict:
    document = m.asks_doc()
    change(document["types"][0]["fields"])
    return document


def _field(fields, name) -> dict:
    return next(field for field in fields if field["name"] == name)


def _refused(document) -> str:
    with pytest.raises(ManifestRefused) as refused:
        r.declared({FILE: document})
    assert refused.value.code == "records" and FILE in refused.value.message
    return refused.value.message


def test_the_three_attributes_read_whole():
    document = _changed(lambda fields: fields.append(
        {"name": "due", "type": "datetime", "default": "2026-12-03T10:00:00+02:00"}))
    ask = r.declared({FILE: document}).type("ask")
    state, answer, priority, made_by = (ask.field(name) for name in ("state", "answer", "priority", "made_by"))
    assert (state.written_by, state.default, state.required) == ("module", "new", True)
    assert (answer.written_by, answer.default) == ("module", None)
    assert (priority.written_by, priority.default) == (None, "normal")
    assert (made_by.type, made_by.written_by, made_by.default, made_by.required) == ("maker", None, None, False)
    assert ask.field("due").default == "2026-12-03T08:00:00.000000Z"
    assert ask.field("question").written_by is None


@pytest.mark.parametrize("name, default", [("priority", "urgent"), ("priority", None), ("question", 5)])
def test_a_default_that_does_not_fit_refuses_the_package(name, default):
    message = _refused(_changed(lambda fields: _field(fields, name).update(default=default)))
    assert f'"{name}"' in message and "default that does not fit" in message


def test_a_required_field_the_module_writes_needs_a_default():
    message = _refused(_changed(lambda fields: _field(fields, "state").pop("default")))
    assert '"state"' in message and "required and written_by module with no default" in message


def test_written_by_takes_only_module():
    message = _refused(_changed(lambda fields: _field(fields, "answer").update(written_by="person")))
    assert "off the format" in message


@pytest.mark.parametrize("extra, said", [({"required": True}, "required"), ({"written_by": "module"}, "written_by"),
                                         ({"default": "x"}, "default")])
def test_a_maker_field_is_never_required_written_by_or_defaulted(extra, said):
    message = _refused(_changed(lambda fields: _field(fields, "made_by").update(extra)))
    assert '"made_by"' in message and f"with {said}" in message


def test_an_action_may_set_a_field_the_module_writes_and_never_a_maker_field():
    document = m.asks_doc()
    assert dict(r.declared({FILE: document}).action("answered").set) == {"state": "answered"}
    document["actions"][0]["set"] = {"made_by": "someone"}
    message = _refused(document)
    assert '"answered"' in message and '"made_by"' in message and "maker field" in message


def test_adding_a_package_with_a_bad_default_is_refused(test_engine, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "AUTOMATOS_VERSION", "dev")
    session, finish = h.savepoint_session(test_engine)
    try:
        with pytest.raises(ManifestRefused) as refused:
            rh.add_module(session, h.workspace(session),
                          doc=_changed(lambda fields: _field(fields, "priority").update(default="urgent")))
        assert refused.value.code == "records" and '"priority"' in refused.value.message
    finally:
        finish()


def test_a_maker_value_fits_only_as_core_writes_it():
    made_by = r.declared({FILE: m.ASKS_DOC}).type("ask").field("made_by")
    for value in (m.by_person(7), m.by_agent(7, 3), m.by_module("acme.ops")):
        assert stored_value(made_by, value) == value and fits(made_by, value)
    for value in ({"by": "person", "person": None, "agent": None, "module": None},
                  {"by": "agent", "person": 7, "agent": None, "module": None},
                  {"by": "module", "person": 7, "agent": None, "module": "acme.ops"},
                  {**m.by_person(7), "names": {}}, {"by": "robot", "person": 7, "agent": None, "module": None},
                  {**m.by_person(7), "person": True}, "Ana Silva"):
        with pytest.raises(Unfit):
            stored_value(made_by, value)
