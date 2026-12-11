"""PRD-288 W3 (§11.4) — a page's components form one tree from ``root``.

Pure checks, no database. Each rule refuses with code 'tree' and a sentence naming the component and the child:
no root, a child that is not there, root named as a child, a component that is the child of two containers, one
named twice by the same container, a component left over, a loop of containers (two, and one that names itself).
A deep tree (Stack in Columns in Stack) passes, and the shape is checked first: a tree problem in a document whose
shape is also wrong is refused for its shape. Since PRD-300 Wave 2 each page is an A2UI message, checked by the one
check of a module's page (``page_format.checked_module_page``); its answer is the page with core's surface id.
"""
from __future__ import annotations

from typing import Any, Dict, List

import pytest

from services.a2ui_pages.document import PageRefused
from tests import helpers_prd288_w3_pages as h
from tests import helpers_prd300_w2_module_pages as w2


def _text(component_id: str) -> Dict[str, Any]:
    return {"id": component_id, "component": "Text", "text": component_id.title()}


def _stack(component_id: str, children: List[str], kind: str = "Stack") -> Dict[str, Any]:
    return {"id": component_id, "component": kind, "children": children}


def _page(*components: Dict[str, Any]) -> Dict[str, Any]:
    return w2.page_of(components)


def _refused(document: Dict[str, Any]) -> PageRefused:
    return w2.refused(document, h.DECLARED)


def _checked(document: Dict[str, Any]) -> Dict[str, Any]:
    return w2.checked(document, h.DECLARED).document


TREE_REFUSALS = {
    "no root": (_page(_stack("top", ["a"]), _text("a")), ('no component has the id "root"',)),
    "a child that is not there": (_page(_stack("root", ["a", "ghost"]), _text("a")),
                                  ('the component "root" names "ghost" as a child', "no component with that id")),
    "root named as a child": (_page(_stack("root", ["box"]), _stack("box", ["root"])),
                              ('the component "box" names "root" as a child', "no one's child")),
    "a child of two containers": (_page(_stack("root", ["left", "right"]), _stack("left", ["a"]), _stack("right", ["a"]),
                                        _text("a")),
                                  ('the component "right" names "a" as a child, and "left" already does',)),
    "a child named twice by one container": (_page(_stack("root", ["a", "a"]), _text("a")),
                                             ('the component "root" names "a" as a child, and "root" already does',)),
    "a component left over": (_page(_stack("root", ["a"]), _text("a"), _text("stray")),
                              ('the component "stray" is the child of no container',)),
    "a loop of two containers": (_page(_stack("root", ["a"]), _text("a"), _stack("x", ["y"]), _stack("y", ["x"])),
                                 ('the component "x" is in a loop of containers that never reaches root',)),
    "a container that names itself": (_page(_stack("root", ["a"]), _text("a"), _stack("self", ["self"])),
                                      ('the component "self" is in a loop',)),
}


@pytest.mark.parametrize("case", sorted(TREE_REFUSALS))
def test_each_tree_rule_refuses_naming_the_component(case):
    document, named = TREE_REFUSALS[case]

    refused = _refused(document)

    assert refused.code == "tree", refused.message
    assert refused.message.startswith(f"{h.WHERE}: ") and refused.message.endswith("."), refused.message
    for text in named:
        assert text in refused.message, refused.message


def test_a_deep_tree_passes_and_root_alone_is_a_page():
    deep = _page(_stack("root", ["head", "cols"]), _text("head"), _stack("cols", ["left", "right"], kind="Columns"),
                 _stack("left", ["a", "b"]), _stack("right", ["c"]), _text("a"), _text("b"), _text("c"))
    assert _checked(deep) == deep

    alone = _page({"id": "root", "component": "Heading", "text": "Incidents"})
    assert _checked(alone) == alone


def test_the_components_may_come_in_any_order():
    document = _page(_text("b"), _stack("box", ["b"]), _stack("root", ["box"]))
    assert _checked(document) == document


def test_the_shape_is_checked_before_the_tree():
    document = _page(_stack("top", ["a"]), {**_text("a"), "onClick": "x()"})
    refused = _refused(document)
    assert refused.code == "shape" and '"onClick"' in refused.message
