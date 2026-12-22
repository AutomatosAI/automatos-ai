"""The words of a Slack message, read in one place (PRD-314 §4.3).

Slack puts a message's words in ``text``, in ``blocks``, in ``attachments`` (a forwarded message is one) or
in several of them. ``message_words`` collects them all. ``services.slack_events`` puts the answer in the
queued event's ``text`` and drops the fields it came from, so the trust gate, the router and the agent all
read the same words, and nothing the gate did not see travels further.

Words Slack repeats (``blocks`` usually says again what ``text`` says) are kept once.
"""
from __future__ import annotations

import html
import re
from typing import Any, Iterator, List, Mapping, Tuple

#: What a file with no title and no name is called.
UNNAMED_FILE = "A file"
_MAX_DEPTH = 16
# For comparing two pieces: a word, or any one other character, so no symbol is lost.
_TOKEN = re.compile(r"\w+|[^\w\s]")
# Slack's own ways of writing a link or a mention: <address|label>, <address>, <@U…>, <#C…>, <!here>.
_LINK = re.compile(r"<((?:https?://|mailto:|tel:|[@#!])[^<>|\s]*)(?:\|([^<>]*))?>")
_QUOTE_MARK = re.compile(r"(?m)^[ \t]*>+[ \t]?")
# A pair of mrkdwn markers around a span. A marker touching a letter or a digit on the outside, or a space
# on the inside, formats nothing in Slack: it is a symbol of the sentence ("2 * 3", "snake_case").
_MARKED = tuple(
    re.compile(rf"(?<![^\W_])(?<!{mark})(?:{mark})(?=[^\s{chars}])(.+?)(?<=[^\s{chars}])(?:{mark})(?![^\W_]|{mark})")
    for mark, chars in ((r"```", "`"), (r"`", "`"), (r"\*", r"\*"), (r"_", "_"), (r"~", "~"))
)
# A rich text run is one line made of these; every other element is a container.
_RUN_TYPES = frozenset({"rich_text_section", "rich_text_quote", "rich_text_preformatted"})
# Where a block, an attachment or a table cell keeps words, or the parts that do; in reading order.
_WORD_KEYS = ("pretext", "author_name", "title", "text", "description", "alt_text", "label", "value")
_PART_KEYS = ("fields", "elements", "accessory", "rows", "blocks", "message_blocks", "message")
_FILE_NAME_KEYS = ("title", "name")


def _items(value: Any) -> List[Any]:
    return value if isinstance(value, list) else []


def _run_element(element: Any) -> str:
    """One piece of a rich text line, written the way ``text`` writes it."""
    if not isinstance(element, Mapping):
        return ""
    text = str(element.get("text") or "")
    written = {
        "link": f"<{element.get('url')}|{text}>" if text else f"<{element.get('url')}>",
        "user": f"<@{element.get('user_id')}>",
        "channel": f"<#{element.get('channel_id')}>",
        "usergroup": f"<!subteam^{element.get('usergroup_id')}>",
        "broadcast": f"<!{element.get('range')}>",
        "emoji": f":{element.get('name')}:",
        "date": str(element.get("fallback") or ""),
    }
    return written.get(str(element.get("type")), text)


def _words_in(node: Any, depth: int = 0) -> Iterator[str]:
    """Every piece of text under a block, an attachment or a list of them."""
    if depth > _MAX_DEPTH:
        return
    if isinstance(node, list):
        for item in node:
            yield from _words_in(item, depth + 1)
        return
    if not isinstance(node, Mapping):
        return
    if node.get("type") in _RUN_TYPES:
        yield "".join(_run_element(element) for element in _items(node.get("elements")))
        return
    for key in _WORD_KEYS:
        value = node.get(key)
        if isinstance(value, str):
            yield value
        else:
            yield from _words_in(value, depth + 1)
    for key in _PART_KEYS:
        yield from _words_in(node.get(key), depth + 1)


def _attachment_words(attachment: Any) -> List[str]:
    """An attachment's words; its plain-text ``fallback`` only when it has no others."""
    found = [piece for piece in _words_in(attachment) if piece.strip()]
    fallback = attachment.get("fallback") if isinstance(attachment, Mapping) else None
    return found or ([fallback] if isinstance(fallback, str) else [])


def _unmarked(text: str) -> str:
    for marked in _MARKED:
        text = marked.sub(r"\1", text)
    return text


def _compared(text: str) -> str:
    """The text as it is compared: every word and every symbol, without what only formats it (mrkdwn markers,
    link and mention brackets, HTML entities, spacing), so the same sentence matches however Slack wrote it."""
    linked = _LINK.sub(lambda link: f" {link.group(1)} {link.group(2) or ''} ", text)
    plain = _unmarked(_QUOTE_MARK.sub("", html.unescape(linked)))
    tokens = _TOKEN.findall(plain)
    return f" {' '.join(tokens)} " if tokens else text.strip()


def _once(pieces: List[str]) -> List[str]:
    """The pieces with words, without any that an earlier one already says."""
    kept: List[str] = []
    seen: Tuple[str, ...] = ()
    for piece in pieces:
        compared = _compared(piece)
        if compared and not any(compared in earlier for earlier in seen):
            kept.append(piece.strip())
            seen = (*seen, compared)
    return kept


def message_words(event: Mapping[str, Any]) -> str:
    """Everything the message says: its text, then what only its blocks or attachments say."""
    text = event.get("text")
    attached = [piece for item in _items(event.get("attachments")) for piece in _attachment_words(item)]
    return "\n".join(_once([text if isinstance(text, str) else "", *_words_in(event.get("blocks")), *attached]))


def _file_name(file: Any) -> str:
    names = [file.get(key) for key in _FILE_NAME_KEYS] if isinstance(file, Mapping) else []
    return next((name.strip() for name in names if isinstance(name, str) and name.strip()), UNNAMED_FILE)


def file_names(event: Mapping[str, Any]) -> List[str]:
    """The names of the message's files, a forwarded message's included."""
    forwarded = [file for item in _items(event.get("attachments")) if isinstance(item, Mapping)
                 for file in _items(item.get("files"))]
    return [_file_name(file) for file in [*_items(event.get("files")), *forwarded]]


__all__ = ["UNNAMED_FILE", "file_names", "message_words"]
