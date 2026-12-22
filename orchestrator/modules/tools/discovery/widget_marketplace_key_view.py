"""PRD-299 wave 4 (the widget Marketplace): what a server key reads of widgets, their reviews and the workspace's
installed widgets.

The three actions read published widgets on every turn, and never a reviewer's account id (``REVIEW_NEVER``). On
a server key's turn, besides:

- a widget's summary and its whole record leave out who made it: the developer's account id and name
  (``DEVELOPER_FIELDS``, R3);
- an installation leaves out who installed it (``user_id``, R3) and the workspace's id, which is the key's own;
- a widget's developer wrote its description, long description, readme and changelog: on the browse and the
  installed list each summary's description (``LIST_WORDS``) is given in one block inside the outside-text mark
  (``WIDGET_WORDS``, ``modules.tools.untrusted_output``), each named by its widget's id, cut inside its mark to
  ``WIDGET_WORDS_CHARS``; one widget's texts (``TEXT_BUDGETS``) each sit inside the mark in its place;
- a review's title and text were written by people outside the workspace: they are given together inside the
  outside-text mark, as one JSON block cut inside its mark to ``REVIEW_WORDS_CHARS``; each review's row keeps its
  id, rating, verified purchase, status and dates;
- a widget's texts are cut, each to its share of what the route answers with its mark counted (``MARK_ROOM``), so
  no mark is ever cut off; the answer names each text it cut (``cut``);
- a read that fails reads one fixed sentence (``WIDGETS_UNREAD``), never the failure's own text.

Every other turn reads each answer as the handler built it. Pure: new dicts, built from the ones given.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Mapping

DEVELOPER_FIELDS = ("developer_id", "developer_name")
REVIEW_NEVER = ("user_id",)
INSTALLATION_FIELDS = ("id", "widget_id", "installed_at", "last_used_at", "use_count")
REVIEW_FIELDS = ("id", "rating", "is_verified_purchase", "status", "created_at", "updated_at")
REVIEW_WORDS = "review_words"
REVIEWS_SOURCE = "widget_marketplace_reviews"
WIDGET_TEXT_SOURCE = "widget_marketplace_text"
BROWSE_TOOL, GET_TOOL, INSTALLED_TOOL = ("platform_browse_widget_marketplace", "platform_get_marketplace_widget",
                                         "platform_list_workspace_widgets")
LIST_WORDS = ("description",)
WIDGET_WORDS = "widget_words"
# The route answers at most 40,000 characters (services/session_tools.MAX_TOOL_RESULT_CHARS): each text of a
# widget in its mark, and the reviews' or the list's words in theirs, take at most this many of them.
TEXT_BUDGETS: Mapping[str, int] = {"description": 2_000, "readme": 10_000, "long_description": 3_000,
                                   "changelog": 3_000}
MARK_ROOM = 1_000  # what a text's budget keeps for its outside-text mark
REVIEW_WORDS_CHARS = 12_000
WIDGET_WORDS_CHARS = 16_000
CUT_MARK = " …(cut)"
WIDGETS_UNREAD = "The widget Marketplace could not be read just now. Try again later."


def without(row: Mapping[str, Any], fields: tuple) -> Dict[str, Any]:
    """``row`` less ``fields``, in a new dict."""
    return {name: value for name, value in row.items() if name not in fields}


def summary_as_a_key_reads(summary: Mapping[str, Any]) -> Dict[str, Any]:
    """A widget's summary with no developer named, and without its description (``list_words`` gives it)."""
    return without(summary, DEVELOPER_FIELDS + LIST_WORDS)


def installation_as_a_key_reads(installation: Mapping[str, Any]) -> Dict[str, Any]:
    """An installation: its ``INSTALLATION_FIELDS`` and its widget's summary as a key reads it."""
    widget = installation.get("widget")
    seen = {name: installation.get(name) for name in INSTALLATION_FIELDS}
    return {**seen, "widget": summary_as_a_key_reads(widget) if isinstance(widget, Mapping) else None}


def list_words(summaries: List[Any], tool_name: str) -> Dict[str, str]:
    """The summaries' descriptions in one block inside the outside-text mark, each named by its widget's id."""
    from modules.tools.untrusted_output import EXTERNAL_SOURCE_KEY, fence_external_tool_output

    words = [{"id": summary.get("id"), **{name: summary.get(name) for name in LIST_WORDS}}
             for summary in summaries if isinstance(summary, Mapping)]
    block = fence_external_tool_output(json.dumps(words, ensure_ascii=False), source=WIDGET_TEXT_SOURCE,
                                       tool_name=tool_name, max_chars=WIDGET_WORDS_CHARS)
    return {WIDGET_WORDS: block, EXTERNAL_SOURCE_KEY: WIDGET_TEXT_SOURCE}


def browse_as_a_key_reads(answer: Mapping[str, Any]) -> Dict[str, Any]:
    """``platform_browse_widget_marketplace``'s answer as a server key reads it (see the module)."""
    widgets = answer.get("widgets") or []
    return {**list_words(widgets, BROWSE_TOOL), **answer,
            "widgets": [summary_as_a_key_reads(widget) for widget in widgets if isinstance(widget, Mapping)]}


def installed_as_a_key_reads(answer: Mapping[str, Any]) -> Dict[str, Any]:
    """``platform_list_workspace_widgets``' answer as a server key reads it (see the module)."""
    rows = [row for row in answer.get("widgets") or [] if isinstance(row, Mapping)]
    return {**list_words([row.get("widget") for row in rows], INSTALLED_TOOL), **answer,
            "widgets": [installation_as_a_key_reads(row) for row in rows]}


def _marked(detail: Mapping[str, Any]) -> Dict[str, Any]:
    """One widget's texts, each cut to its budget less ``MARK_ROOM`` and given inside the outside-text mark."""
    from modules.tools.untrusted_output import fence_external_tool_output

    cut: List[str] = []
    shown = dict(detail)
    for name, most in TEXT_BUDGETS.items():
        value = shown.get(name)
        if not isinstance(value, str) or not value:
            continue
        room = most - MARK_ROOM
        if len(value) > room:
            value, cut = value[: room - len(CUT_MARK)] + CUT_MARK, [*cut, name]
        shown[name] = fence_external_tool_output(value, source=WIDGET_TEXT_SOURCE, tool_name=GET_TOOL,
                                                 max_chars=most)
    return {**shown, "cut": cut}


def _review_words(reviews: List[Mapping[str, Any]]) -> str:
    from modules.tools.untrusted_output import fence_external_tool_output

    words = [{"id": review.get("id"), "title": review.get("title"), "body": review.get("body")} for review in reviews]
    return fence_external_tool_output(json.dumps(words, ensure_ascii=False), source=REVIEWS_SOURCE,
                                      tool_name=GET_TOOL, max_chars=REVIEW_WORDS_CHARS)


def widget_as_a_key_reads(answer: Mapping[str, Any]) -> Dict[str, Any]:
    """``platform_get_marketplace_widget``'s answer as a server key reads it (see the module)."""
    from modules.tools.untrusted_output import EXTERNAL_SOURCE_KEY

    if not answer.get("success"):
        return dict(answer)
    widget = _marked(without(answer.get("widget") or {}, DEVELOPER_FIELDS))
    shown = {**answer, "widget": widget, EXTERNAL_SOURCE_KEY: WIDGET_TEXT_SOURCE}
    reviews = answer.get("reviews")
    if not isinstance(reviews, list):
        return shown
    rows = [{name: review.get(name) for name in REVIEW_FIELDS} for review in reviews if isinstance(review, Mapping)]
    return {**shown, "reviews": rows, REVIEW_WORDS: _review_words(reviews), EXTERNAL_SOURCE_KEY: REVIEWS_SOURCE}


__all__ = ["CUT_MARK", "DEVELOPER_FIELDS", "INSTALLATION_FIELDS", "LIST_WORDS", "MARK_ROOM", "REVIEW_FIELDS",
           "REVIEW_NEVER", "REVIEW_WORDS", "REVIEW_WORDS_CHARS", "TEXT_BUDGETS", "WIDGETS_UNREAD", "WIDGET_TEXT_SOURCE",
           "WIDGET_WORDS", "WIDGET_WORDS_CHARS", "browse_as_a_key_reads", "installation_as_a_key_reads",
           "installed_as_a_key_reads", "list_words", "summary_as_a_key_reads", "widget_as_a_key_reads", "without"]
