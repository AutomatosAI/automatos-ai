"""PRD-288 Wave 1 (D16, US-103): which workspace roles hold a module's permission keys.

A key is ``<namespace>.<slug>:<name>``, and its name decides: ``read`` from viewer up, ``write`` from
editor up, ``manage`` and every other name for admins and owners. No role, an unknown role and a
key with no name hold nothing. The rule lives in the one authorization authority
(``modules/policy/roles.py``), and ``ROLE_PERMISSIONS`` does not change. Pure: no database.
"""
from __future__ import annotations

import pytest

from modules.policy.roles import ROLE_PERMISSIONS, module_key_held

MODULE = "acme.example"
HELD = {
    "read": {"owner", "admin", "editor", "viewer"},
    "write": {"owner", "admin", "editor"},
    "manage": {"owner", "admin"},
    "approve": {"owner", "admin"},  # any other name: admins and owners
}


@pytest.mark.parametrize("name", sorted(HELD))
@pytest.mark.parametrize("role", ["owner", "admin", "editor", "viewer"])
def test_each_role_holds_a_key_by_its_name(role, name):
    assert module_key_held(role, f"{MODULE}:{name}") is (role in HELD[name])


@pytest.mark.parametrize("role", [None, "", "member", "super_admin", "OWNER"])
def test_no_role_or_an_unknown_role_holds_nothing(role):
    assert module_key_held(role, f"{MODULE}:read") is False


@pytest.mark.parametrize("key", ["", f"{MODULE}", f"{MODULE}:", None])
def test_a_key_with_no_name_is_held_by_no_one(key):
    assert module_key_held("owner", key) is False


def test_the_core_matrix_holds_no_module_key():
    every = {permission for permissions in ROLE_PERMISSIONS.values() for permission in permissions}
    assert not {permission for permission in every if permission.startswith(f"{MODULE}:")}
