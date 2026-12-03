"""PRD-288 §11.4 — the one error raised when a page document is refused.

``document.py`` re-exports it, so a caller imports it from there (``services.described_pages.document.PageRefused``).
"""
from __future__ import annotations

from typing import Any, Optional

from services.module_host.errors import shown

# What each code means:
# 'shape'   the document is not one the format allows: a key it does not have (at any depth), a value of the wrong
#           type, over its cap or off its form, a component not in the catalogue, an id twice, a Button with both
#           or neither of action and open
# 'tree'    the components do not form one tree from root: no root, a child that is not there, a component that is
#           the child of two containers or of none, root named as a child, a loop
# 'name'    a type, field, action or page the module does not have, or a field of a kind the property does not take,
#           or a where value that does not fit its field
# 'locked'  the page is locked, so a workspace cannot keep its own version (§11.6; raised by the page's owner)
PAGE_REFUSAL_CODES = ("shape", "tree", "name", "locked")


class PageRefused(Exception):
    """A page document the host refuses. ``code`` is one of ``PAGE_REFUSAL_CODES``; ``message`` is one sentence for a
    person that names where the document is, the component's id and the name that broke the rule."""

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


__all__ = ["PAGE_REFUSAL_CODES", "PageRefused", "component_label"]
