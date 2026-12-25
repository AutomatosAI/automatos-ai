"""Whether a ticket names a thing. A ticket that is about something else must never pass for one that is about this change."""
from __future__ import annotations

import re
from typing import Any, List, Mapping

from services.workflow_engine.format.values import in_text


def not_named(things: Mapping[str, Any], text: str) -> List[str]:
    """The ones of ``things`` that ``text`` does not name, letter for letter. Each value of a list has to be there. None is
    named by nothing."""
    said = " ".join(text.split())
    return [what for what, value in things.items() if value is None or not all(_names(said, " ".join(in_text(one).split())) for one in _each(value))]


def _each(value: Any) -> List[Any]:
    return value if isinstance(value, list) else [value]


def _names(text: str, value: str) -> bool:
    """``12`` is named by ``#12`` and not by ``112``, ``12.3``, ``v1.12`` or ``12:30``. ``acme/web`` is not named by ``acme/web-admin``."""
    if not value:
        return True
    before = r"(?<![\w-])(?<!\w\.)" + (r"(?<!\d[:,/])" if value[0].isdigit() else "")
    after = r"(?![\w-])(?!\.\w)" + (r"(?![:,/]\d)" if value[-1].isdigit() else "")
    return re.search(before + re.escape(value) + after, text) is not None
