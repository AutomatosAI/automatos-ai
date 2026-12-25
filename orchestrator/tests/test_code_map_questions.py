"""Questions about the code map, and the call graph of a symbol named in short.

- "What depends on X?" lists what depends on X; "What does X depend on?" lists what X depends on,
  X being the name and not a word beside it ("the function X").
- A general question looks for its own words, not for the whole sentence. One made only of the words questions
  are built with looks for those of them that also name code.
- A call graph asked for by a short name joins its root to its edges under one name.

Pure: a stand-in session answers the statements.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS

import pytest

import tests.conftest as _conftest

_conftest._restore_real_app_modules()

from modules.codegraph.codegraph_service import CodeGraphService  # noqa: E402
from modules.codegraph.search.nl_code_search import NLCodeSearch  # noqa: E402

SERVICE = NS(id=1, name="UserService", qualified_name="users.py::UserService", file_path="users.py",
             symbol_type="class")
DEPENDENT = NS(name="login", qualified_name="auth.py::login", file_path="auth.py", relationship_type="calls")
DEPENDENCY = NS(name="connect", qualified_name="db.py::connect", file_path="db.py", relationship_type="calls")


class _CodeMap:
    """One project where ``login`` calls ``UserService``, which calls ``connect``."""

    def __init__(self):
        self.asked = []

    def execute(self, statement, params=None):
        sql = str(statement)
        self.asked.append((sql, params))
        if "FROM codegraph_projects" in sql:
            rows = [NS(id=4, name="shop")]
        elif "r.to_symbol_id = :tid" in sql:
            rows = [DEPENDENT]
        elif "r.from_symbol_id = :tid" in sql:
            rows = [DEPENDENCY]
        else:
            rows = [SERVICE] if (params or {}).get("sym") == SERVICE.name else []
        return NS(fetchone=lambda: rows[0] if rows else None, fetchall=lambda: rows)


@pytest.mark.parametrize("question, direction, name", [
    ("What depends on UserService?", "dependents", "login"),
    ("Which modules depend on the UserService?", "dependents", "login"),
    ("Show me everything that depends on UserService", "dependents", "login"),
    ("What uses UserService?", "dependents", "login"),
    ("What do all classes that depend on UserService have in common?", "dependents", "login"),
    ("What do those files that depend on UserService do?", "dependents", "login"),
    ("What do the modules which depend on UserService share?", "dependents", "login"),
    ("What does UserService depend on?", "dependencies", "connect"),
    ("What does the UserService class depend on in this project?", "dependencies", "connect"),
    ("What are the dependencies of UserService?", "dependencies", "connect"),
])
def test_a_question_about_dependencies_is_answered_in_the_direction_it_asks(question, direction, name):
    answer = asyncio.run(NLCodeSearch(_CodeMap()).query(question, 4, "ws-1"))
    assert answer["query_type"] == "dependency" and answer["target_symbol"] == "UserService"
    [found] = answer["results"]
    assert found["direction"] == direction and [item["name"] for item in found["items"]] == [name]


@pytest.mark.parametrize("question, name", [
    ("what does the function parse_file depend on", "parse_file"),
    ("what does the class AuthService depend on", "AuthService"),
    ("What does class `AuthService` depend on in this project?", "AuthService"),
    ("what does the helper parse_file depend on", "parse_file"),
    ("what does my AuthService depend on", "AuthService"),
    ("what does that AuthService class depend on in this project", "AuthService"),
    ("what does the hook useAuth depend on", "useAuth"),
    ("what does the module billing depend on", "billing"),
    ("what does the billing module depend on", "billing"),
    ("what does the get method depend on", "get"),
    ("what does login directly depend on", "login"),
    ("what does the file depend on", "file"),
])
def test_what_x_depends_on_is_asked_of_the_name_and_not_of_a_word_beside_it(question, name):
    answer = asyncio.run(NLCodeSearch(_CodeMap()).query(question, 4, "ws-1"))
    assert (answer["query_type"], answer["target_symbol"]) == ("dependency", name)


@pytest.mark.parametrize("question, patterns", [
    ("Show me all API endpoints", ["%api%", "%endpoint%"]),
    ("Where is the user_id of an address checked?", ["%user\\_id%", "%address%", "%checked%"]),
    # A word that questions are built with counts when the question has no other
    ("repository", ["%repository%"]),
    ("all", ["%all%"]),
    ("Show me the Repository class", ["%show%", "%repository%", "%class%"]),
])
def test_a_general_question_looks_for_its_own_words(question, patterns):
    code_map = _CodeMap()
    asyncio.run(NLCodeSearch(code_map).query(question, 4, "ws-1"))
    assert code_map.asked[-1][1]["patterns"] == patterns


def test_a_question_with_no_word_of_its_own_asks_the_database_nothing():
    code_map = _CodeMap()
    assert asyncio.run(NLCodeSearch(code_map)._semantic_search("What is this?", 4, "ws-1")) == []
    assert code_map.asked == []


class _CallGraph:
    """``run`` and ``load`` call each other; both are functions of ``app.py``."""

    symbols = {name: NS(id=number, symbol_type="function", name=name, qualified_name=f"app.py::{name}",
                        file_path="app.py", line_number=number) for number, name in enumerate(("run", "load"), 1)}

    def execute(self, statement, params=None):
        sql = str(statement)
        if "FROM codegraph_projects" in sql:
            rows = [NS(id=4)]
        elif "codegraph_relationships" in sql:
            other = "load" if params["symbol_id"] == 1 else "run"
            rows = [NS(qualified_name=f"app.py::{other}", relationship_type="calls")]
        else:
            column = "qualified_name" if "qualified_name = :symbol" in sql else "name"
            rows = [symbol for symbol in self.symbols.values() if getattr(symbol, column) == params["symbol"]]
        return NS(fetchone=lambda: rows[0] if rows else None, fetchall=lambda: rows)


@pytest.mark.parametrize("asked", ["run", "app.py::run"])
def test_a_call_graph_joins_its_root_to_its_edges_however_the_root_was_named(asked):
    service = CodeGraphService.__new__(CodeGraphService)
    service.db = _CallGraph()
    graph = asyncio.run(service.get_call_graph("shop", asked, depth=2, direction="outgoing", workspace_id="ws-1"))

    assert graph["root_symbol"] == "app.py::run"
    assert [node["symbol"] for node in graph["nodes"]] == ["app.py::run", "app.py::load"]  # each once
    assert [(edge["from"], edge["to"]) for edge in graph["edges"]] == [
        ("app.py::run", "app.py::load"), ("app.py::load", "app.py::run")]


def test_a_symbol_that_is_not_in_the_map_gives_an_empty_graph_under_the_name_asked_for():
    service = CodeGraphService.__new__(CodeGraphService)
    service.db = _CallGraph()
    graph = asyncio.run(service.get_call_graph("shop", "missing", workspace_id="ws-1"))
    assert (graph["root_symbol"], graph["nodes"], graph["edges"]) == ("missing", [], [])
