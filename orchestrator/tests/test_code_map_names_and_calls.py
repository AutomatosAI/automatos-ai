"""What the code map calls a definition, and what it says a call calls.

- A definition has its own name, whatever stands before it: not its return type (Java, C#, C, C++), not its
  one parameter (an arrow function), not the trait a Rust ``impl`` is of. A Go method has one.
- A call of ``object.method()`` calls the method, in every language, never the object, and says what the
  object is called.
"""
from __future__ import annotations

import pytest

import tests.conftest as _conftest

_conftest._restore_real_app_modules()

from modules.codegraph.parsers.treesitter_parser import TreeSitterParser  # noqa: E402

NAMES = {
    ".java": ("class Person {\n  public String getName() { return name; }\n}\n", {"Person", "getName"}),
    ".cs": ("class Person {\n  public Address GetHome() { return home; }\n}\n", {"Person", "GetHome"}),
    ".c": ("Node *find(int id) { return 0; }\nNode make(void) { Node n; return n; }\n", {"find", "make"}),
    ".cpp": ("class Shop {\n  Item first() { return items[0]; }\n};\n"
             "Item &Shop::last() { return items[1]; }\n", {"Shop", "first", "last"}),
    ".go": ("package shop\n\nfunc (s *Shop) Total() Money { return s.total }\n", {"Total"}),
    ".rs": ("struct Shop;\nimpl Polite for Shop {\n  fn bow(&self) -> Reply { Reply }\n}\n", {"Shop", "bow"}),
    ".js": ("const double = x => x * 2;\nconst ids = items.map(item => item.id);\n", {"double"}),
    ".ts": ("const double = (x: number) => x * 2;\nitems.forEach(item => use(item));\n", {"double"}),
}

# Each source calls ``save`` on an object, from ``run``: the source, and the object's name.
METHOD_CALLS = {
    "own.py": ("class Shop:\n    def run(self):\n        self.save()\n", "self"),
    "base.py": ("class Shop(Base):\n    def run(self):\n        super().save()\n", "super"),
    "other.py": ("def run(shop):\n    shop.save()\n", "shop"),
    "chain.py": ("def run(shop):\n    shop.cart.save()\n", "cart"),
    "accent.py": ("NAME = 'café'\n\n\ndef run(shop):\n    shop.save()\n", "shop"),
    "unnamed.py": ("def run(shops):\n    shops[0].save()\n", ""),
    "a.js": ("function run(shop) { shop.save(); }\n", "shop"),
    "lines.js": ("function run(shop) {\n  shop\n    ?.save();\n}\n", "shop"),
    "a.ts": ("function run(shop: Shop) { shop.cart.save(); }\n", "cart"),
    "A.java": ("class A {\n  void run() { shop.save(); }\n}\n", "shop"),
    "a.go": ("package a\n\nfunc run(shop Shop) { shop.save() }\n", "shop"),
    "a.rs": ("fn run(shop: Shop) { shop.save(); }\n", "shop"),
    "scope.rs": ("fn run() { Shop::save(); }\n", "Shop"),
    "a.c": ("void run(struct shop *shop) { shop->save(); }\n", "shop"),
    "a.cpp": ("void run(Shop &shop) { shop.save(); }\n", "shop"),
    "scope.cpp": ("void run() { int saved = Shop::save(); }\n", "Shop"),
    "a.rb": ("def run(shop)\n  shop.save(1)\nend\n", "shop"),
    "a.kt": ("fun run(shop: Shop) { shop.save() }\n", "shop"),
    "a.swift": ("func run(shop: Shop) { shop.save() }\n", "shop"),
}

# Each source calls ``save`` on no object, from ``run``.
PLAIN_CALLS = {
    "a.py": "def run():\n    save()\n",
    "a.js": "function run() { save(); }\n",
    "A.java": "class A {\n  void run() { save(); }\n}\n",
    "a.cpp": "void run() { save(); }\n",
    "a.rb": "def run\n  save(1)\nend\n",
    "a.kt": "fun run() { save() }\n",
    "a.swift": "func run() { save() }\n",
}


@pytest.fixture(scope="module")
def parser() -> TreeSitterParser:
    return TreeSitterParser()


@pytest.mark.parametrize("extension", sorted(NAMES))
def test_a_definition_has_its_own_name(parser, extension):
    source, names = NAMES[extension]
    result = parser.parse_file(f"sample{extension}", source)
    assert result.errors == []
    assert {symbol.name for symbol in result.symbols} == names


@pytest.mark.parametrize("name", sorted(METHOD_CALLS))
def test_a_method_call_calls_the_method_and_not_the_object(parser, name):
    source, receiver = METHOD_CALLS[name]
    result = parser.parse_file(name, source)
    assert result.errors == []
    calls = [(link.from_symbol, link.to_symbol_name, link.metadata["receiver"]) for link in result.relationships
             if link.relationship_type == "calls" and link.to_symbol_name != "super"]
    assert calls == [(f"{name}::run", "save", receiver)]


@pytest.mark.parametrize("name", sorted(PLAIN_CALLS))
def test_a_plain_call_names_no_object(parser, name):
    result = parser.parse_file(name, PLAIN_CALLS[name])
    [call] = [link for link in result.relationships if link.relationship_type == "calls"]
    assert call.to_symbol_name == "save" and "receiver" not in call.metadata


def test_calls_inside_an_unnamed_arrow_function_belong_to_the_function_around_it(parser):
    result = parser.parse_file("a.js", "function run(items) { items.forEach(item => save(item)); }\n")
    assert {(link.from_symbol, link.to_symbol_name) for link in result.relationships} == {
        ("a.js::run", "forEach"), ("a.js::run", "save")}
