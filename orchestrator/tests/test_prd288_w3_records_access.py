"""PRD-288 Wave 3 (§11.3 "Who may"; D35, D36, D39, D44): ``services/module_host/records/access.py``.

The pure rules, one by one, over a module state built in the test:

* who reaches a module's records: the module's own key; a manager in every state, and after the package is
  gone while the workspace still holds records; a member only while the module is present, allowed and on
  (read-only counts); a plain server key, another module's key and a person with no role never;
* reading a type by its read key; changing one: the module's state first (409 with its own reason), then the
  type's change key or the action's key (403); the module's key by ``records:write``;
* who is served a sensitive value, and that a caller who is not cannot filter or sort on its field, nor on a
  name that resolves to no declared field (it fails closed);
* exporting (a manager, never a key) and deleting the module's data (the owner alone, never a key).
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from core.auth.scopes import RECORDS_READ, RECORDS_WRITE
from services.module_host import states
from services.module_host.records import access
from services.module_host.records.access import Caller
from services.module_host.states import Flag

MID = "acme.incidents"
OTHER = "acme.other"
ON_PLAN = "This workspace's plan does not cover it."
MISSING = "It is not fully installed."
ENDED = "The contract ended."


def _state(word=states.ON, *, present=True, allowed=True, on=True, read_only=False, reason=None):
    """A module's state as the rules read it."""
    return SimpleNamespace(state=word, present=Flag(present, None if present else MISSING),
                           allowed=Flag(allowed, None if allowed else ON_PLAN),
                           on=Flag(on, None if on else states.SWITCHED_OFF), read_only=read_only,
                           read_only_reason=reason)


ON = _state()
OFF = _state(states.OFF, on=False)
READ_ONLY = _state(states.READ_ONLY, read_only=True, reason=ENDED)
NOT_ALLOWED = _state(states.NOT_ALLOWED, allowed=False)
NOT_PRESENT = _state(states.NOT_PRESENT, present=False)


def person(role):
    return Caller(role=role)


def key(module_id=MID, scopes=(RECORDS_READ, RECORDS_WRITE)):
    return Caller(is_key=True, key_module=module_id, key_scopes=frozenset(scopes))


PLAIN_KEY = Caller(is_key=True, key_scopes=frozenset({RECORDS_READ, RECORDS_WRITE}))


def _refusal(decision):
    return decision.allowed, decision.status, decision.message


# --------------------------------------------------------------------------- reaching the module


def test_a_module_key_is_its_own_full_name():
    assert access.key_of(MID, "manage") == f"{MID}:manage"


def test_only_the_module_s_own_key_reaches_it():
    assert access.may_reach(key(), MID, ON, False).allowed
    assert _refusal(access.may_reach(key(OTHER), MID, ON, True)) == (
        False, 403, access.OTHER_MODULES_KEY.format(module=MID))
    assert _refusal(access.may_reach(PLAIN_KEY, MID, ON, True)) == (False, 403, access.PLAIN_KEY.format(module=MID))
    assert _refusal(access.may_reach(key(), MID, None, True)) == (False, 404, access.UNKNOWN_MODULE)


def test_a_person_with_no_role_reaches_nothing():
    assert _refusal(access.may_reach(person(None), MID, ON, True)) == (False, 403, access.NO_ROLE.format(module=MID))


@pytest.mark.parametrize("role", ["owner", "admin"])
@pytest.mark.parametrize("state", [ON, OFF, READ_ONLY, NOT_ALLOWED, NOT_PRESENT])
def test_a_manager_reaches_the_records_in_every_state(role, state):
    assert access.may_reach(person(role), MID, state, False).allowed


@pytest.mark.parametrize("role", ["owner", "admin"])
def test_a_manager_reaches_them_after_the_package_is_gone_only_while_records_remain(role):
    assert access.may_reach(person(role), MID, None, True).allowed
    assert _refusal(access.may_reach(person(role), MID, None, False)) == (False, 404, access.UNKNOWN_MODULE)


@pytest.mark.parametrize("role", ["editor", "viewer"])
def test_a_member_reaches_them_only_while_the_module_is_on_here(role):
    assert access.may_reach(person(role), MID, ON, False).allowed
    assert access.may_reach(person(role), MID, READ_ONLY, False).allowed
    for state in (OFF, NOT_ALLOWED, NOT_PRESENT):
        assert _refusal(access.may_reach(person(role), MID, state, True)) == (
            False, 404, access.NOT_ON_HERE.format(module=MID))
    assert _refusal(access.may_reach(person(role), MID, None, True)) == (False, 404, access.UNKNOWN_MODULE)


# --------------------------------------------------------------------------- reading and changing a type


def test_reading_a_type_needs_its_read_key_unless_a_manager_or_the_module_s_key():
    assert access.may_read_type(person("viewer"), MID, "read", "Incident").allowed
    assert _refusal(access.may_read_type(person("editor"), MID, "audit", "Incident")) == (
        False, 403, access.CANT_READ.format(label="Incident", module=MID))
    assert access.may_read_type(person("admin"), MID, "audit", "Incident").allowed
    assert access.may_read_type(key(), MID, "audit", "Incident").allowed
    assert not access.may_read_type(key(OTHER), MID, "read", "Incident").allowed


def test_a_change_needs_the_module_on_and_not_read_only_with_the_state_s_own_reason():
    cases = {
        None: access.PACKAGE_GONE.format(module=MID),
        OFF: access.STATE_STOPS.format(module=MID, reason=states.SWITCHED_OFF),
        READ_ONLY: access.STATE_STOPS.format(module=MID, reason=ENDED),
        NOT_ALLOWED: access.STATE_STOPS.format(module=MID, reason=ON_PLAN),
        NOT_PRESENT: access.STATE_STOPS.format(module=MID, reason=MISSING),
    }
    for state, sentence in cases.items():
        assert _refusal(access.may_change(person("owner"), MID, state, "manage", "Incident")) == (False, 409, sentence)
    assert access.write_block(ON, MID) is None


def test_the_state_is_asked_before_the_role():
    assert access.may_change(person("viewer"), MID, READ_ONLY, "manage", "Incident").status == 409


def test_a_change_needs_the_type_s_change_key():
    assert access.may_change(person("editor"), MID, ON, "write", "Note").allowed
    assert _refusal(access.may_change(person("editor"), MID, ON, "manage", "Incident")) == (
        False, 403, access.CANT_CHANGE.format(label="Incident", module=MID))
    assert _refusal(access.may_change(person("viewer"), MID, ON, "write", "Note")) == (
        False, 403, access.CANT_CHANGE.format(label="Note", module=MID))
    assert access.may_change(person("admin"), MID, ON, "manage", "Incident").allowed


def test_the_module_s_key_changes_with_records_write_whatever_the_type_s_key():
    assert access.may_change(key(), MID, ON, "manage", "Incident").allowed
    assert _refusal(access.may_change(key(scopes=(RECORDS_READ,)), MID, ON, "manage", "Incident")) == (
        False, 403, access.KEY_CANT_WRITE.format(module=MID))
    assert not access.holds_change(key(OTHER), MID, "manage")
    assert not access.holds_change(PLAIN_KEY, MID, "manage")


# --------------------------------------------------------------------------- sensitive values


def test_a_sensitive_value_goes_to_the_change_key_s_holders_and_the_module_s_key():
    assert access.sees_sensitive(person("admin"), MID, "manage")
    assert access.sees_sensitive(person("editor"), MID, "write")
    assert not access.sees_sensitive(person("editor"), MID, "manage")
    assert not access.sees_sensitive(person("viewer"), MID, "write")
    assert access.sees_sensitive(key(), MID, "manage")
    assert not access.sees_sensitive(key(OTHER), MID, "manage")


class _Type:
    """A record type as ``may_filter`` reads it: its fields by name."""

    FIELDS = {
        "reporter": SimpleNamespace(name="reporter", label="Reporter", sensitive=True),
        "badge": SimpleNamespace(name="badge", label="", sensitive=True),
        "status": SimpleNamespace(name="status", label="Status", sensitive=False),
    }

    def field(self, name):
        return self.FIELDS.get(name)


def test_a_caller_not_served_a_sensitive_value_cannot_filter_or_sort_on_its_field():
    record_type = _Type()
    hidden = access.HIDDEN_FIELD.format(label="Reporter")
    assert _refusal(access.may_filter(record_type, ("status", "reporter"), None, False)) == (False, 403, hidden)
    assert _refusal(access.may_filter(record_type, (), "reporter", False)) == (False, 403, hidden)
    assert access.may_filter(record_type, (), "badge", False).message == access.HIDDEN_FIELD.format(label="badge")
    assert access.may_filter(record_type, ("status",), "status", False).allowed
    assert access.may_filter(record_type, ("status",), access.SORT_BY_CREATED, False).allowed


@pytest.mark.parametrize("where, sort, named", [
    (("Reporter",), None, "Reporter"), ((" reporter",), None, " reporter"), (("nothing",), None, "nothing"),
    ((), "REPORTER", "REPORTER"), ((access.SORT_BY_CREATED,), None, access.SORT_BY_CREATED),
])
def test_it_fails_closed_on_a_name_that_resolves_to_no_declared_field(where, sort, named):
    assert _refusal(access.may_filter(_Type(), where, sort, False)) == (
        False, 403, access.HIDDEN_FIELD.format(label=named))


def test_a_caller_served_sensitive_values_filters_and_sorts_on_them():
    assert access.may_filter(_Type(), ("reporter",), "reporter", True).allowed


# --------------------------------------------------------------------------- the module's data, whole


def test_exporting_is_a_manager_s_and_never_a_key_s():
    assert access.may_export(person("owner"), MID).allowed and access.may_export(person("admin"), MID).allowed
    for role in ("editor", "viewer"):
        assert _refusal(access.may_export(person(role), MID)) == (
            False, 403, access.EXPORT_MANAGERS_ONLY.format(module=MID))
    assert _refusal(access.may_export(key(), MID)) == (False, 403, access.KEY_NEVER_EXPORTS)


def test_deleting_the_module_s_data_is_the_owner_s_alone():
    assert access.may_delete_all(person("owner"), MID).allowed
    for role in ("admin", "editor", "viewer", None):
        assert _refusal(access.may_delete_all(person(role), MID)) == (
            False, 403, access.DELETE_OWNER_ONLY.format(module=MID))
    assert _refusal(access.may_delete_all(key(), MID)) == (False, 403, access.KEY_NEVER_DELETES)
