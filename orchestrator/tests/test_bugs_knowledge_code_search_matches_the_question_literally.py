"""The code graph's symbol search matches the words of a question literally.

``NLCodeSearch._semantic_search`` looks for each word of the question with ILIKE, where ``_`` stands for any one
character, ``%`` for any run of them, and a backslash escapes. A stand-in session records the statement and its
parameters: what is pinned is the patterns and the statement's ESCAPE clause, still held to the project and the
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
    # % and the backslash end a word; an underscore is part of one, and is escaped
    assert params == {"pid": 4, "wid": "ws-1", "patterns": ["%100%", "%\\_done%"]}
    assert sql.count("ILIKE pattern ESCAPE '\\'") == 3 and "project_id = :pid AND workspace_id = :wid" in sql


def test_a_pattern_escapes_all_three():
    from modules.codegraph.search.nl_code_search import _contains

    assert _contains("100%_done\\x") == "%100\\%\\_done\\\\x%"


def test_only_the_first_hundred_characters_of_a_word_and_the_first_ten_words_are_matched():
    from modules.codegraph.search.nl_code_search import NLCodeSearch

    db = _Db()
    asyncio.run(NLCodeSearch(db)._semantic_search("a" * 150, 4, "ws-1"))
    assert db.calls[0][1]["patterns"] == ["%" + "a" * 100 + "%"]
    asyncio.run(NLCodeSearch(db)._semantic_search(" ".join(f"word{n}" for n in range(30)), 4, "ws-1"))
    assert db.calls[1][1]["patterns"] == [f"%word{n}%" for n in range(10)]
