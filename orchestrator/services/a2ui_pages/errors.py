"""PRD-300 §5.3: the one error raised when a page document in A2UI 1.0 is refused.

``document.py`` re-exports it, so a caller imports it from there (``services.a2ui_pages.document.PageRefused``).
"""
from __future__ import annotations

from typing import Any, Optional

from services.module_host.errors import shown

# What each code means:
# 'shape'   the document is not one the format allows: over its size, not one createSurface message of version 1.0
#           on core's catalogue, a key the envelope or a component does not take, a value of the wrong type, over
#           its cap or off its form, a component not in the catalogue, an id twice, a function call or a template
# 'tree'    the components do not form one tree from root: no root, a child that is not there, a component that is
#           the child of two containers or of none, root named as a child, a loop, a Section inside a Section
# 'a2ui'    the A2UI library (a2ui-core) says the message is not valid A2UI 1.0 on core's catalogue, or the library
#           failed while checking it
# 'name'    what the document names does not fit its kind: a component a dashboard does not use, a feed it does
#           not declare, a binding outside its own feeds, a binding on a module's page
PAGE_REFUSAL_CODES = ("shape", "tree", "a2ui", "name")
SHAPE, TREE, A2UI, NAME = PAGE_REFUSAL_CODES


class PageRefused(Exception):
    """A page document core refuses. ``code`` is one of ``PAGE_REFUSAL_CODES``; ``message`` is one sentence for a
    person that names where the document is, the component's id and what broke the rule."""

    code: str
    message: str

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def component_label(item: Any, index: Optional[int] = None) -> str:
    """How a refusal names a component: its id in quotes when it has one in text, else its place in the list."""
    if isinstance(item, dict) and isinstance(item.get("id"), str):
        return shown(item["id"])
    return f"at place {index + 1}" if index is not None else "with no id"


__all__ = ["A2UI", "NAME", "PAGE_REFUSAL_CODES", "PageRefused", "SHAPE", "TREE", "component_label"]
