"""PRD-320 US-106: a workflow as cards, arrows and words, drawn from its file by code and never by a model.

Rule 15: the picture shows everything the file does. A change to the file that does not show here is a fault."""
from __future__ import annotations

from typing import Any, Dict

from services.workflow_engine.format import Graph
from services.workflow_engine.format.spec import Body, Catalogue, kind_of
from services.workflow_engine.picture.place import place
from services.workflow_engine.picture.say import Say


def draw(body: Body, catalogue: Catalogue) -> Dict[str, Any]:
    """``head`` says what the whole workflow is. Each card has its words, and its place as a row and a column. Each arrow has
    the places it goes through, so that it passes beside the cards in between."""
    say, graph = Say(body, catalogue), Graph(body)
    places, arrows = place({one: graph.steps[one].get("after", []) for one in graph.order})
    return {
        "head": say.head(),
        "cards": [{
            "id": step["id"], "kind": kind_of(step), "title": step["title"], "after": step.get("after", []),
            "changes": say.changes(step), "unapproved": say.unapproved(step), "lines": say.lines(step), "place": places[step["id"]],
        } for step in (graph.steps[one] for one in graph.order)],
        "arrows": [{**arrow, "maybe": graph.may_be_skipped(arrow["to"])} for arrow in arrows],
    }


__all__ = ["draw"]
