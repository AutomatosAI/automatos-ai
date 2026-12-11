"""PRD-299 wave 4 (the widget Marketplace): what a server key reads of widgets, their reviews and the workspace's
installed widgets.

The three actions read published widgets on every turn, and never a reviewer's account id (``REVIEW_NEVER``). On
a server key's turn, besides:

- a widget's summary and its whole record leave out who made it: the developer's account id and name
  (``DEVELOPER_FIELDS``, R3);
- an installation leaves out who installed it (``user_id``, R3) and the workspace's id, which is the key's own;
- a review's title and text were written by people outside the workspace: they are given together inside the
  outside-text mark (``modules.tools.untrusted_output``), as one JSON block cut inside its mark to
  ``REVIEW_WORDS_CHARS``; each review's row keeps its id, rating, verified purchase, status and dates;
- a widget's long texts (``TEXT_BUDGETS``) are cut, each to its share of what the route answers, so the mark of
  the reviews is never cut off; the answer names each text it cut (``cut``);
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
REVIEWS_TOOL = "platform_get_marketplace_widget"
# The route answers at most 40,000 characters (services/session_tools.MAX_TOOL_RESULT_CHARS): each long text of a
# widget, and the reviews' words in their mark, take at most this many of them.
TEXT_BUDGETS: Mapping[str, int] = {"readme": 10_000, "long_description": 3_000, "changelog": 3_000}
REVIEW_WORDS_CHARS = 12_000
CUT_MARK = " …(cut)"
WIDGETS_UNREAD = "The widget Marketplace could not be read just now. Try again later."


def without(row: Mapping[str, Any], fields: tuple) -> Dict[str, Any]:
    """``row`` less ``fields``, in a new dict."""
    return {name: value for name, value in row.items() if name not in fields}


def summary_as_a_key_reads(summary: Mapping[str, Any]) -> Dict[str, Any]:
    """A widget's summary with no developer named."""
    return without(summary, DEVELOPER_FIELDS)


def installation_as_a_key_reads(installation: Mapping[str, Any]) -> Dict[str, Any]:
    """An installation: its ``INSTALLATION_FIELDS`` and its widget's summary as a key reads it."""
    widget = installation.get("widget")
    seen = {name: installation.get(name) for name in INSTALLATION_FIELDS}
    return {**seen, "widget": summary_as_a_key_reads(widget) if isinstance(widget, Mapping) else None}


def _cut(detail: Mapping[str, Any]) -> Dict[str, Any]:
    cut: List[str] = []
    shown = dict(detail)
    for name, most in TEXT_BUDGETS.items():
        value = shown.get(name)
        if isinstance(value, str) and len(value) > most:
            shown[name] = value[: most - len(CUT_MARK)] + CUT_MARK
            cut.append(name)
    return {**shown, "cut": cut}


def _review_words(reviews: List[Mapping[str, Any]]) -> str:
    from modules.tools.untrusted_output import fence_external_tool_output

    words = [{"id": review.get("id"), "title": review.get("title"), "body": review.get("body")} for review in reviews]
    return fence_external_tool_output(json.dumps(words, ensure_ascii=False), source=REVIEWS_SOURCE,
                                      tool_name=REVIEWS_TOOL, max_chars=REVIEW_WORDS_CHARS)


def widget_as_a_key_reads(answer: Mapping[str, Any]) -> Dict[str, Any]:
    """``platform_get_marketplace_widget``'s answer as a server key reads it (see the module)."""
    if not answer.get("success"):
        return dict(answer)
    shown = {**answer, "widget": _cut(summary_as_a_key_reads(answer.get("widget") or {}))}
    reviews = answer.get("reviews")
    if not isinstance(reviews, list):
        return shown
    from modules.tools.untrusted_output import EXTERNAL_SOURCE_KEY

    rows = [{name: review.get(name) for name in REVIEW_FIELDS} for review in reviews if isinstance(review, Mapping)]
    return {**shown, "reviews": rows, REVIEW_WORDS: _review_words(reviews), EXTERNAL_SOURCE_KEY: REVIEWS_SOURCE}


__all__ = ["CUT_MARK", "DEVELOPER_FIELDS", "INSTALLATION_FIELDS", "REVIEW_FIELDS", "REVIEW_NEVER", "REVIEW_WORDS",
           "REVIEW_WORDS_CHARS", "TEXT_BUDGETS", "WIDGETS_UNREAD", "installation_as_a_key_reads",
           "summary_as_a_key_reads", "widget_as_a_key_reads", "without"]
