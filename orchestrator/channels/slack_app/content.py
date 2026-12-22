"""The words of a Slack message, read in one place (PRD-314 §4.3).

Slack puts a message's words in ``text``, in ``blocks``, in ``attachments`` (a forwarded message is one) or
in several of them. ``message_words`` collects them all. ``services.slack_events`` puts the answer in the
queued event's ``text`` and drops the fields it came from, so the trust gate, the router and the agent all
read the same words, and nothing the gate did not see travels further.

Words Slack repeats (``blocks`` usually says again what ``text`` says) are kept once.
"""
from __future__ import annotations

import re
from typing import Any, Dict, Iterator, List, Mapping, Set, Tuple

#: What a file with no title and no name is called.
UNNAMED_FILE = "A file"
_MAX_DEPTH = 16
# For comparing two pieces: a word, a run of whitespace, or any one other character, so no symbol is lost and
# neither is where the spaces are.
_TOKEN = re.compile(r"\w+|\s+|[^\w\s]")
_BETWEEN = "\x00"  # between tokens, so that one piece is found in another only on whole tokens
# Slack's own ways of writing a link or a mention: <address|label>, <address>, <@U…>, <#C…>, <!here>.
_LINK = re.compile(r"<((?:https?://|mailto:|tel:|[@#!])[^<>|\s]*)(?:\|([^<>]*))?>")
# The only three characters Slack escapes; "&" last, so an escaped "&lt;" stays the words "&lt;".
_ESCAPED = (("&lt;", "<"), ("&gt;", ">"), ("&amp;", "&"))
_QUOTE_MARK = re.compile(r"(?m)^[ \t]*>+[ \t]?")
# The mrkdwn markers, and the line breaks no pair of them reaches across.
_MARK_OR_BREAK = re.compile(r"\n|```|[`*_~]")
# Past these, a piece is kept without being compared: a repeat stays, and no word is ever lost.
_MAX_COMPARED_PIECES = 200
_MAX_COMPARED_CHARS = 100_000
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


def _formats(text: str, mark: "re.Match[str]") -> Tuple[bool, bool]:
    """Whether this marker can open and can close a formatted span. One touching a letter or a digit on the
    outside, or a space on the inside, formats nothing in Slack: it is a symbol of the sentence ("2 * 3",
    "snake_case")."""
    same = mark.group()[0]
    before = text[mark.start() - 1] if mark.start() else " "
    after = text[mark.end()] if mark.end() < len(text) else " "
    if same in (before, after):
        return False, False
    return not before.isalnum() and not after.isspace(), not before.isspace() and not after.isalnum()


def _unmarked(text: str) -> str:
    """``text`` without its pairs of formatting markers. Marker removal is linear: one pass."""
    opened: Dict[str, "re.Match[str]"] = {}
    paired: List[Tuple[int, int]] = []
    for mark in _MARK_OR_BREAK.finditer(text):
        kind = mark.group()
        if kind == "\n":
            opened.clear()
            continue
        opens, closes = _formats(text, mark)
        if closes and kind in opened:
            paired += [opened.pop(kind).span(), mark.span()]
        elif opens:
            opened.setdefault(kind, mark)
    kept, start = [], 0
    for begin, end in sorted(paired):
        kept.append(text[start:begin])
        start = end
    return "".join([*kept, text[start:]])


def _unescaped(text: str) -> str:
    """``text`` with the three characters Slack escapes put back; any other entity is the person's own words."""
    for escaped, character in _ESCAPED:
        text = text.replace(escaped, character)
    return text


def _compared(text: str) -> str:
    """The text as it is compared: every word, every symbol and whether space parts them (one run of it is as
    good as another), without what only formats it (mrkdwn markers, link and mention brackets, Slack's
    escapes), so the same sentence matches however Slack wrote it."""
    linked = _LINK.sub(lambda link: f"{link.group(1)} {link.group(2)}" if link.group(2) else link.group(1), text)
    plain = _unmarked(_QUOTE_MARK.sub("", _unescaped(linked)))
    tokens = [" " if token.isspace() else token for token in _TOKEN.findall(plain.strip())]
    return _BETWEEN.join(["", *tokens, ""]) if tokens else text.strip()


def _once(spoken: List[str], attached: List[str]) -> List[str]:
    """The pieces with words, without repeats. A piece of ``spoken`` (the text, then the blocks, which repeat
    parts of it) goes when an earlier one already says it; a piece of ``attached`` only when an earlier piece
    is the same from end to end: "do not delete it" does not say what a forwarded "delete it" says."""
    kept: List[str] = []
    seen: List[str] = []
    whole: Set[str] = set()
    length = 0
    for place, piece in enumerate([*spoken, *attached]):
        length += len(piece)
        if len(seen) >= _MAX_COMPARED_PIECES or length > _MAX_COMPARED_CHARS:
            if piece.strip():
                kept.append(piece.strip())
            continue
        compared = _compared(piece)
        said = compared in whole if place >= len(spoken) else any(compared in earlier for earlier in seen)
        if compared and not said:
            kept.append(piece.strip())
            seen.append(compared)
            whole.add(compared)
    return kept


def message_words(event: Mapping[str, Any]) -> str:
    """Everything the message says: its text, then what only its blocks or attachments say."""
    text = event.get("text")
    spoken = [text if isinstance(text, str) else "", *_words_in(event.get("blocks"))]
    attached = [piece for item in _items(event.get("attachments")) for piece in _attachment_words(item)]
    return "\n".join(_once(spoken, attached))


def _file_name(file: Any) -> str:
    names = [file.get(key) for key in _FILE_NAME_KEYS] if isinstance(file, Mapping) else []
    return next((name.strip() for name in names if isinstance(name, str) and name.strip()), UNNAMED_FILE)


def file_names(event: Mapping[str, Any]) -> List[str]:
    """The names of the message's files, a forwarded message's included."""
    forwarded = [file for item in _items(event.get("attachments")) if isinstance(item, Mapping)
                 for file in _items(item.get("files"))]
    return [_file_name(file) for file in [*_items(event.get("files")), *forwarded]]


__all__ = ["UNNAMED_FILE", "file_names", "message_words"]
