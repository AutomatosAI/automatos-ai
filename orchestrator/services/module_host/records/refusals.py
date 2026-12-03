"""PRD-288 §11.3 — the one error the record store raises when it refuses a read or a write.

``RecordRefused`` carries a ``code`` the route turns into its answer, and one sentence for a person that names
the field, the rule or the thing that is missing:

* ``data``    the data breaks the record's type (the route's 422), or a query names a field it cannot use;
* ``kept``    the record is younger than its type's ``keep_days`` (409, D37);
* ``missing`` the record is not one of this module, type and workspace (404);
* ``export``  deleting a module's data before an export that finished after the newest change (409, D39).

It lives in a module of its own so that the value checks (``rules.py``) and the store (``store.py``) can both
raise it; ``store.py`` exports it under its own name, as the lanes' interface sheet lists it.
"""
from __future__ import annotations

REFUSED_DATA = "data"
REFUSED_KEPT = "kept"
REFUSED_MISSING = "missing"
REFUSED_EXPORT = "export"
RECORD_REFUSAL_CODES = (REFUSED_DATA, REFUSED_KEPT, REFUSED_MISSING, REFUSED_EXPORT)


class RecordRefused(Exception):
    """A record read or write the store refuses: ``code`` (one of ``RECORD_REFUSAL_CODES``) and ``message``, one
    sentence for a person."""

    code: str
    message: str

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


__all__ = ["RECORD_REFUSAL_CODES", "REFUSED_DATA", "REFUSED_EXPORT", "REFUSED_KEPT", "REFUSED_MISSING",
           "RecordRefused"]
