"""PRD-315 2.3: an agent's own words, without the tool calls a model wrote into them as text.

Some models answer with a tool call spelled out in the text, in their provider's markup, in place of a real call.
An agent's report then read "<tool_call_begin>function<tool_sep>..." on the Command Center. ``as_written`` is what a
report's writers and readers pass the text through: the writers so that it is not saved, the readers so that
reports saved before are clean too.

Only a whole call is taken out: its opening mark followed by what a call holds (a name and a separator, a JSON
object, or an ``invoke``). Prose that names a tool or quotes a mark, and an example inside a code block or
backticks, are left as they are. ``handlers_asks.clean_question`` is not this: it cuts a question at the first mark
of one format and keeps the options that follow it.

A call that was cut off before its closing mark goes as far as its own paragraph (or its JSON block) does, never
over the next heading.
"""
from __future__ import annotations

import re
from typing import TypeVar

Text = TypeVar("Text")

# What a report says when a tool call was all the model wrote.
NOTHING_WRITTEN = "The run ended on a tool call and wrote nothing."

_CODE_FENCE = "```"
_BLANK_LINES = re.compile(r"\n{3,}")

# The marks some providers put around a call: "<|tool_call_begin|>", with a full-width bar, a "▁" for "_", or bare.
_GAP = r"[_▁ ]"


def _mark(name: str) -> str:
    return rf"<[|｜]?{name.replace('~', _GAP)}[|｜]?>"


_CALLS_BEGIN = _mark(r"tool~calls(?:~section)?~begin")
_CALLS_END = _mark(r"tool~calls(?:~section)?~end")
_CALL_BEGIN = _mark(r"tool~call~begin")
_CALL_END = _mark(r"tool~call~end")
_ARGUMENTS = _mark(r"tool(?:~call)?(?:~argument)?~(?:sep|begin)")

# What follows an ``invoke`` that is a call and not a word in a sentence: a parameter, its end, or nothing more.
_INVOKE_HOLDS = r"\s*(?:<(?:\w+:)?parameter\b|</(?:\w+:)?invoke>|\Z)"

# The rest of a call with no closing mark: through its JSON block when it has one, else to the end of its paragraph.
_CUT_OFF = (r"(?:[^\n]*\n```\w*\n(?:(?!\n```|\n#{1,6} ).)*\n```"
            r"|[^\n]*(?:\n(?!\s*\n|#{1,6} )[^\n]*)*)")


def _call(opens: str, closes: str) -> str:
    """A call from ``opens`` to its own ``closes``, or cut off before it."""
    return rf"{opens}(?:(?:(?!{opens}).)*?{closes}|{_CUT_OFF})"


_TOOL_CALLS = re.compile(
    "|".join((
        _call(rf"(?:{_CALLS_BEGIN}\s*)?{_CALL_BEGIN}(?=\s*[\w.:/-]*\s*(?:{_ARGUMENTS}|\Z))",
              rf"{_CALL_END}(?:\s*{_CALLS_END})?"),
        rf"{_CALLS_BEGIN}\s*\Z",
        _call(r"<tool_calls?>(?=\s*[{\[<])", r"</tool_calls?>"),
        _call(r"<(?:\w+:)?function_calls>(?=\s*<(?:\w+:)?invoke\b)", r"</(?:\w+:)?function_calls>"),
        _call(rf"<(?:\w+:)?invoke\s+name=[^>\n]*(?:>(?={_INVOKE_HOLDS})|\Z)", r"</(?:\w+:)?invoke>"),
        _call(r"<function=[\w.-]+>(?=\s*[{<])", r"</function>"),
    )),
    re.DOTALL,
)


def _unless_quoted(found: re.Match[str]) -> str:
    """Nothing in place of a call; a call shown as an example (in a code block, or in backticks on its line) stays."""
    before = found.string[:found.start()]
    in_backticks = before.rsplit("\n", 1)[-1].count("`") % 2 == 1
    quoted = in_backticks or before.count(_CODE_FENCE) % 2 == 1
    return found.group(0) if quoted else ""


def as_written(text: Text) -> Text | str:
    """``text`` without the tool calls written into it, and ``NOTHING_WRITTEN`` when they were all it held. Text that
    holds none, blank text, and a value that is not text come back unchanged."""
    if not isinstance(text, str) or not text.strip():
        return text
    kept = _TOOL_CALLS.sub(_unless_quoted, text)
    if kept == text:
        return text
    return _BLANK_LINES.sub("\n\n", kept).strip() or NOTHING_WRITTEN


__all__ = ["NOTHING_WRITTEN", "as_written"]
