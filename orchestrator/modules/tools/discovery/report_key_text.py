"""PRD-299 US-301 (reports): a report's own words as a server key holding ``agent_reports:read`` reads them.

A report the platform files for a finished ticket, heartbeat or Playbook run (``services.task_report``,
``services.heartbeat_report``, ``services.playbook_report``) writes the run's figures into its text: the
"## Execution Metrics" block (model, calls, tokens, cost: ``services.report_metrics.metrics_lines``), a
Playbook's "## Models Used" list and each step's tokens, and a Playbook report's summary
("2 steps · $0.3928 · 117721 ms · …"). A ticket's report quotes the ticket's stored error under "## Error",
and a CLI session's report has a "## <CLI> session" section with the host's working directory, the session's
transcript path, the files it touched and how to take the session over. On a server key's turn:

- the figure lines of the metrics block (``FIGURE_LINES``) and the models list are left out, and so are a
  step's tokens and a summary's cost (the analytics category's, which a report key does not read);
- the "## Error" section reads as one fixed sentence (``FAILED_TEXT``), the stored error never;
- a CLI session's section is left out whole (paths on the host and the volume);
- an agent's name, where the key does not also hold ``agents:read``, reads as ``agent #<id>``.

The rest of a report's text is given as written. Pure: each function returns a new string.
"""
from __future__ import annotations

import re
from typing import List, Optional

FAILED_TEXT = "It failed. What the failure said is not given to a key."
# The lines of the metrics block a key does not read: the model, the calls, the tokens, the cost.
FIGURE_LINES = ("- Model:", "- Primary model:", "- LLM calls:", "- Tokens (in/out/total):", "- Cost:")
SECTION_MARK = "## "
TITLE_MARK = "# "
MODELS_SECTION = "## Models Used"
ERROR_SECTION = "## Error"
SESSION_SECTION = re.compile(r"^## .+ session\s*$")
# What the platform's task report writes after its "## Error" section: only one of these ends it, so a stored
# error that itself holds a heading line is never read as the start of a kept section.
AFTER_THE_ERROR = ("## Result", "## Execution Metrics")
STEP_FIGURES = re.compile(r" · (?:\d+ tokens(?: across its \d+ runs)?|tokens not recorded) · ")
SUMMARY_COST = re.compile(r"^(\d+ steps) · (?:\$\d+(?:\.\d+)?|plan usage|cost not recorded) · ")
KEEP, DROP, ERROR = "keep", "drop", "error"
AGENT_CALLED = "agent #{agent_id}"


def _opens_a_section(line: str, mode: str) -> bool:
    """Whether ``line`` ends the section being read: any heading, but in the error only what follows it."""
    if mode == ERROR:
        return line.rstrip() in AFTER_THE_ERROR or bool(SESSION_SECTION.match(line.rstrip()))
    return line.startswith(SECTION_MARK) or line.startswith(TITLE_MARK)


def _mode_of(heading: str) -> str:
    """What a key reads of the section ``heading`` opens."""
    stripped = heading.rstrip()
    if stripped == MODELS_SECTION or SESSION_SECTION.match(stripped):
        return DROP
    return ERROR if stripped == ERROR_SECTION else KEEP


def _line_as_read(line: str) -> Optional[str]:
    """A line of a kept section as a key reads it; None for a figure line."""
    if line.lstrip().startswith(FIGURE_LINES):
        return None
    return STEP_FIGURES.sub(" · ", line)


def _heading_as_read(mode: str, line: str) -> List[str]:
    """What a section's heading becomes: itself; itself and the fixed sentence (the error); nothing (dropped)."""
    if mode == DROP:
        return []
    return [line, FAILED_TEXT] if mode == ERROR else [line]


def without_figures(content: str) -> str:
    """A report's markdown as a key reads it (see the module): figures, the stored error and a CLI session's
    section left out or replaced."""
    kept: List[str] = []
    mode = KEEP
    for line in content.split("\n"):
        if _opens_a_section(line, mode):
            mode = _mode_of(line)
            kept = [*kept, *_heading_as_read(mode, line)]
            continue
        seen = _line_as_read(line) if mode == KEEP else None
        if seen is not None:
            kept = [*kept, seen]
    return "\n".join(kept)


def summary_without_cost(summary: str) -> str:
    """A report's summary without a Playbook report's cost segment."""
    return SUMMARY_COST.sub(r"\1 · ", summary)


def agent_unnamed(text: str, agent_name: Optional[str], agent_id: Optional[int]) -> str:
    """``text`` with the agent's name as ``agent #<id>``; as it is when the report names no agent by id."""
    if not agent_name or agent_id is None:
        return text
    return text.replace(agent_name, AGENT_CALLED.format(agent_id=agent_id))


__all__ = ["FAILED_TEXT", "FIGURE_LINES", "agent_unnamed", "summary_without_cost", "without_figures"]
