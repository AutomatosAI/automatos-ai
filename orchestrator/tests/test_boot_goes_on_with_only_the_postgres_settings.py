"""The check between the core and the extensions at start-up asks one thing: does the database answer?

An install that names its database with the ``POSTGRES_*`` settings and no ``DATABASE_URL`` is as
ready as any other. Only a database that does not answer stops the extensions from loading.
"""
from __future__ import annotations

import pytest

import main


class _Session:
    def __init__(self, error=None):
        self.error, self.closed = error, False

    def execute(self, _statement):
        if self.error:
            raise self.error

    def close(self):
        self.closed = True


def test_a_database_named_by_its_parts_passes(monkeypatch):
    session = _Session()
    monkeypatch.setattr(main, "SessionLocal", lambda: session)
    monkeypatch.setattr(main.config, "DATABASE_URL", None)

    main._trust_gate()
    assert session.closed


def test_a_database_that_does_not_answer_fails_it(monkeypatch):
    session = _Session(ConnectionError("connection refused"))
    monkeypatch.setattr(main, "SessionLocal", lambda: session)

    with pytest.raises(main.TrustGateError, match="database unreachable: connection refused"):
        main._trust_gate()
    assert session.closed
