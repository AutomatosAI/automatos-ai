"""The code graph's symbol search matches a question's text literally.

``NLCodeSearch._semantic_search`` put the question into its ILIKE pattern as typed, so a ``%`` or ``_`` in it
matched any run of characters or any one character. A stand-in session records the statement and its
parameters: what is pinned is the pattern and the statement's ESCAPE clause, still held to the project and the
workspace.
"""
from __future__ import annotations

import asyncio


class _Rows:
    def fetchall(self):
        return []


class _Db:
    def __init__(self):
        self.calls = []

    def execute(self, statement, params=None):
        self.calls.append((str(statement), params))
        return _Rows()


def test_a_percent_sign_an_underscore_and_a_backslash_in_the_question_are_matched_as_typed():
    from modules.codegraph.search.nl_code_search import NLCodeSearch

    db = _Db()
    assert asyncio.run(NLCodeSearch(db)._semantic_search("100%_done\\x", 4, "ws-1")) == []
    [(sql, params)] = db.calls
    assert params == {"pid": 4, "wid": "ws-1", "q": "%100\\%\\_done\\\\x%"}
    assert sql.count("ILIKE :q ESCAPE '\\'") == 3 and "project_id = :pid AND workspace_id = :wid" in sql


def test_only_the_first_hundred_characters_are_matched():
    from modules.codegraph.search.nl_code_search import NLCodeSearch

    db = _Db()
    asyncio.run(NLCodeSearch(db)._semantic_search("a" * 150, 4, "ws-1"))
    assert db.calls[0][1]["q"] == "%" + "a" * 100 + "%"
