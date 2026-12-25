"""A workflow file, read and checked."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Optional

from services.workflow_engine.format.errors import BadWorkflow, Fault
from services.workflow_engine.format.meaning import check_meaning
from services.workflow_engine.format.reader import line_of, read, refuse_leaks
from services.workflow_engine.format.shape import check_shape
from services.workflow_engine.format.spec import Body, Catalogue
from services.workflow_engine.format.starting import check_starts


@dataclass(frozen=True)
class Parsed:
    """The file word for word, what it says, and a digest that names exactly this text."""

    text: str
    body: Body

    @property
    def digest(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()


def parse(text: str, catalogue: Catalogue) -> Parsed:
    """Read ``text``, or raise ``BadWorkflow`` with the first thing that is wrong and its line."""
    return Parsed(text=text, body=_checked(text, catalogue))


def name_without_the_checks(text: str) -> str:
    """The name of a file that some workspace may be able to use. Which checks there are, only that workspace can say."""
    return str(_checked(text, None)["name"])


def _checked(text: str, catalogue: Optional[Catalogue]) -> Body:
    refuse_leaks(text)
    body, lines = read(text)
    try:
        check_shape(body)
        check_starts(body)
        if catalogue is not None:
            check_meaning(body, catalogue)
    except Fault as fault:
        raise BadWorkflow(str(fault), line_of(lines, fault.path)) from fault
    return body
