"""A server key's chat turn locks the key's row only on the turn that makes its service user."""
from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

from api.chat_server_key import service_user_for

KEY_ID, USER_ID = "key-1", 41
LOCKED = {"with_for_update": True, "populate_existing": True}


class _Keys:
    """A session that answers each read of the key with the next row it is given, and makes nothing."""

    def __init__(self, *rows):
        self.rows, self.reads = list(rows), []

    def get(self, _model, key_id, **how):
        assert key_id == KEY_ID
        self.reads.append(how)
        return self.rows.pop(0)

    def add(self, _user):
        pytest.fail("the key already has its user")


def _key(service_user_id):
    return NS(id=KEY_ID, name="Site", service_user_id=service_user_id)


def test_a_key_that_has_its_user_is_read_without_a_lock():
    keys = _Keys(_key(USER_ID))

    assert service_user_for(keys, KEY_ID) == USER_ID
    assert keys.reads == [{}]


def test_a_user_made_while_this_turn_waited_for_the_lock_is_the_one_used():
    keys = _Keys(_key(None), _key(USER_ID))

    assert service_user_for(keys, KEY_ID) == USER_ID
    assert keys.reads == [{}, LOCKED], "the row is read again under the lock, not taken from the session"
