"""The picture of a change: every step of both versions, each one marked as new, changed, gone or the same, and a list in words.

Like the picture itself, it is drawn from the two files by code. A step that is only in the old version stays on it, marked gone."""
from __future__ import annotations

from graphlib import CycleError, TopologicalSorter
from typing import Any, Dict, List, Optional, Tuple

from services.workflow_engine.compare.align import with_the_new_ids
from services.workflow_engine.compare.cases import Paths
from services.workflow_engine.compare.warnings import warnings
from services.workflow_engine.format.spec import Body, Catalogue
from services.workflow_engine.picture import draw
from services.workflow_engine.picture.place import place
from services.workflow_engine.picture.say import in_words

SAME, NEW, CHANGED, GONE = "same", "new", "changed", "gone"
Card = Dict[str, Any]
Link = Tuple[str, str]
_HEAD = (("title", "Its name"), ("about", "What each run is about"), ("starts", "What starts it"), ("facts", "What it asks for"))


def compare(old: Optional[Body], new: Body, catalogue: Catalogue) -> Dict[str, Any]:
    """``picture``, with a ``state`` on each card and arrow and ``was`` on a card that says something else now; ``changes``, the
    list in words; and ``warnings``. A workflow that is new has nothing to be compared with, so it has only its picture."""
    now = draw(new, catalogue)
    if old is None:
        return {"picture": now, "changes": [], "warnings": []}
    old = with_the_new_ids(old, new)
    was = draw(old, catalogue)
    cards = _cards(was, now)
    return {"picture": {**now, **_placed(cards, was, now)}, "changes": [*_of_the_head(was["head"], now["head"]), *_in_words(cards)],
            "warnings": warnings(Paths(old, catalogue), Paths(new, catalogue))}


def _cards(was: Dict[str, Any], now: Dict[str, Any]) -> List[Card]:
    before = {card["id"]: card for card in was["cards"]}
    cards = [_against(before.pop(card["id"], None), card) for card in now["cards"]]
    return cards + [{**card, "state": GONE, "was": None} for card in before.values()]


def _against(old: Optional[Card], new: Card) -> Card:
    if old is None:
        return {**new, "state": NEW, "was": None}
    said = [{name: card[name] for name in ("kind", "title", "lines")} for card in (old, new)]
    if said[0] == said[1] and set(old["after"]) == set(new["after"]):
        return {**new, "state": SAME, "was": None}
    lines = [{**line, "new": line not in old["lines"]} for line in new["lines"]]
    return {**new, "lines": lines, "state": CHANGED, "was": {
        "title": old["title"], "after": old["after"], "lines": [line for line in old["lines"] if line not in new["lines"]]}}


# --- the picture of both ---------------------------------------------------------------------------------------------------------

def _placed(cards: List[Card], was: Dict[str, Any], now: Dict[str, Any]) -> Dict[str, Any]:
    new, old = ({(arrow["from"], arrow["to"]): arrow["maybe"] for arrow in drawn["arrows"]} for drawn in (now, was))
    links = {**old, **new}
    try:
        after = _in_order(cards, links)
    except CycleError:  # the order was turned round. What came before what is in the list of changes then, and not on the picture
        links = new
        after = _in_order(cards, links)
    places, arrows = place(after)
    return {"cards": [{**card, "place": places[card["id"]]} for card in cards],
            "arrows": [{**arrow, "maybe": links[link], "state": SAME if link in old and link in new else NEW if link in new else GONE}
                       for arrow in arrows for link in [(arrow["from"], arrow["to"])]]}


def _in_order(cards: List[Card], links: Dict[Link, bool]) -> Dict[str, List[str]]:
    after = {card["id"]: [one for one, other in links if other == card["id"]] for card in cards}
    return {one: after[one] for one in TopologicalSorter(after).static_order()}


# --- the list in words --------------------------------------------------------------------------------------------------------------

def _of_the_head(was: Dict[str, Any], now: Dict[str, Any]) -> List[Dict[str, Any]]:
    def said(head: Dict[str, Any], field: str) -> List[str]:
        if field == "about":
            return [in_words({"parts": head[field]})]
        return [f"{fact['label']}: {fact['says']}" for fact in head[field]] if field == "facts" else [head[field]]
    both = [(title, said(was, field), said(now, field)) for field, title in _HEAD]
    return [_change(CHANGED, title, old, new) for title, old, new in both if old != new]


def _in_words(cards: List[Card]) -> List[Dict[str, Any]]:
    titles = {card["id"]: card["title"] for card in cards}

    def comes_after(ids: List[str]) -> str:
        return f"Comes after {', '.join(f'“{titles[one]}”' for one in ids)}" if ids else "Comes first"
    said = []
    for card in cards:
        old, lines = card["was"], [in_words(line) for line in card["lines"]]
        if card["state"] == NEW:
            said.append(_change(NEW, card["title"], [], lines))
        elif card["state"] == GONE:
            said.append(_change(GONE, card["title"], lines, []))
        elif old is not None:
            was, now = [in_words(line) for line in old["lines"]], [in_words(line) for line in card["lines"] if line["new"]]
            if set(old["after"]) != set(card["after"]):
                was, now = [*was, comes_after(old["after"])], [*now, comes_after(card["after"])]
            if old["title"] != card["title"]:
                was, now = [f"Called “{old['title']}”", *was], [f"Called “{card['title']}”", *now]
            said.append(_change(CHANGED, card["title"], was, now))
    return said


def _change(what: str, title: str, was: List[str], now: List[str]) -> Dict[str, Any]:
    return {"what": what, "title": title, "was": was, "now": now}
