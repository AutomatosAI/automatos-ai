"""PRD-299 US-301 (reports): a report's own words as a server key holding ``agent_reports:read`` reads them.

A report the platform files for a finished ticket, heartbeat or Playbook run (``services.task_report``,
``services.heartbeat_report``, ``services.playbook_report``, and the orchestrator's heartbeat in
``services.heartbeat_service``) writes the run's figures into its text: the "## Execution Metrics" block
(model, calls, tokens, cost: ``services.report_metrics.metrics_lines``), the orchestrator's "## Metrics"
block ("- Tokens used: N"), a Playbook's "## Models Used" list and each step's tokens, and a Playbook
report's summary ("2 steps · $0.3928 · 117721 ms · …"). A ticket's report quotes the ticket's stored error
under "## Error", a heartbeat's report gives each failed check's stored words as "- **error:** <words>"
(also ``llm_error`` and ``exec_error``), and a CLI session's report has a "## <CLI> session" section with the
host's working directory, the session's transcript path, the files it touched and how to take the session
over. On a server key's turn:

- the figure lines (``FIGURE_LINES``) and the models list are left out, and so are a step's tokens and a
  summary's cost (the analytics category's, which a report key does not read);
- the "## Error" section reads as one fixed sentence (``FAILED_TEXT``), the stored error never. The stored
  error is written as it was, so a line inside it can look like one of the report's own headings: the
  section is cut from "## Error" to the LAST heading the platform writes after it (``AFTER_THE_ERROR`` or a
  session's), or to the end when none follows, so nothing the stored error holds is ever read as the start
  of a kept section (a failed ticket's "## Result", the run's own words, goes with it);
- a failed check's line keeps its check and reads ``FAILED_TEXT`` as its words (``FAILED_CHECKS``), and the
  lines its words run on to are left out;
- a CLI session's section is left out whole (paths on the host and the volume);
- an agent's name, where the key does not also hold ``agents:read``, reads as ``agent #<id>``.

The rest of a report's text is given as written. Pure: each function returns a new string.
"""
from __future__ import annotations

import re
from typing import List, Optional, Tuple

FAILED_TEXT = "It failed. What the failure said is not given to a key."
# The figure lines a key does not read: the model, the calls, the tokens, the cost (the "## Execution
# Metrics" block every report kind shares, and the orchestrator heartbeat's "## Metrics" block).
FIGURE_LINES = ("- Model:", "- Primary model:", "- LLM calls:", "- Tokens (in/out/total):", "- Cost:",
                "- Tokens used:")
SECTION_MARK = "## "
TITLE_MARK = "# "
MODELS_SECTION = "## Models Used"
ERROR_SECTION = "## Error"
SESSION_SECTION = re.compile(r"^## .+ session\s*$")
# The headings the platform's task report writes after its "## Error" section (with a session's heading).
AFTER_THE_ERROR = ("## Result", "## Execution Metrics")
# A heartbeat's checks (services.heartbeat_service, services.heartbeat_report), one line each:
# "- **<check>:** <words>". The words of a failed check are its stored failure; they run to the next check's
# line or to a heading the heartbeat writes after its checks.
FAILED_CHECKS = ("error", "llm_error", "exec_error")
FAILED_CHECK_LINE = re.compile(r"^(\s*- \*\*(?:" + "|".join(FAILED_CHECKS) + r"):\*\*)(?: .*)?$")
CHECK_LINE = re.compile(r"^\s*- \*\*[^*]+:\*\*")
AFTER_THE_CHECKS = ("## Actions Taken", "## Execution Metrics", "## Metrics")
STEP_FIGURES = re.compile(r" · (?:\d+ tokens(?: across its \d+ runs)?|tokens not recorded) · ")
SUMMARY_COST = re.compile(r"^(\d+ steps) · (?:\$\d+(?:\.\d+)?|plan usage|cost not recorded) · ")
KEEP, DROP, FAILED = "keep", "drop", "failed"
AGENT_CALLED = "agent #{agent_id}"


def _opens_a_section(line: str) -> bool:
    """Whether ``line`` is a heading, which ends the section being read."""
    return line.startswith(SECTION_MARK) or line.startswith(TITLE_MARK)


def _mode_of(heading: str) -> str:
    """What a key reads of the section ``heading`` opens."""
    stripped = heading.rstrip()
    return DROP if stripped == MODELS_SECTION or SESSION_SECTION.match(stripped) else KEEP


def _is_after_the_error(line: str) -> bool:
    """Whether ``line`` is one of the headings the platform writes after a report's "## Error" section."""
    stripped = line.rstrip()
    return stripped in AFTER_THE_ERROR or bool(SESSION_SECTION.match(stripped))


def _line_as_read(line: str) -> Optional[str]:
    """A line of a kept section as a key reads it: None for a figure line; a step's tokens left out."""
    if line.lstrip().startswith(FIGURE_LINES):
        return None
    return STEP_FIGURES.sub(" · ", line)


def _ends_a_failure(line: str) -> bool:
    """Whether ``line`` ends a failed check's words: the next check's line, or a heading the heartbeat
    writes after its checks."""
    return bool(CHECK_LINE.match(line)) or line.rstrip() in AFTER_THE_CHECKS


def _step(mode: str, line: str) -> Tuple[str, List[str]]:
    """The mode after ``line`` (in a section read as ``mode``) and what a key reads of it."""
    if mode == FAILED and not _ends_a_failure(line):
        return FAILED, []
    if _opens_a_section(line):
        opened = _mode_of(line)
        return opened, [line] if opened == KEEP else []
    if mode == DROP:
        return DROP, []
    failed = FAILED_CHECK_LINE.match(line)
    if failed:
        return FAILED, [f"{failed.group(1)} {FAILED_TEXT}"]
    seen = _line_as_read(line)
    return KEEP, [seen] if seen is not None else []


def _sections_read(lines: List[str]) -> List[str]:
    """``lines`` (with no "## Error" section) as a key reads them: dropped sections, figure lines and a failed
    check's words left out or replaced."""
    kept: List[str] = []
    mode = KEEP
    for line in lines:
        mode, seen = _step(mode, line)
        kept = [*kept, *seen]
    return kept


def _end_of_the_error(lines: List[str], start: int) -> int:
    """Where the "## Error" section at ``start`` ends: the LAST platform heading after it, or the end."""
    after = [index for index in range(start + 1, len(lines)) if _is_after_the_error(lines[index])]
    return after[-1] if after else len(lines)


def _lines_read(lines: List[str]) -> List[str]:
    """``lines`` as a key reads them: each "## Error" section cut out (see the module) and read as
    ``FAILED_TEXT``, the rest through ``_sections_read``."""
    start = next((index for index, line in enumerate(lines) if line.rstrip() == ERROR_SECTION), None)
    if start is None:
        return _sections_read(lines)
    end = _end_of_the_error(lines, start)
    return [*_sections_read(lines[:start]), lines[start], FAILED_TEXT, *_lines_read(lines[end:])]


def without_figures(content: str) -> str:
    """A report's markdown as a key reads it (see the module): figures, the stored error, a failed check's
    words and a CLI session's section left out or replaced."""
    return "\n".join(_lines_read(content.split("\n")))


def summary_without_cost(summary: str) -> str:
    """A report's summary without a Playbook report's cost segment."""
    return SUMMARY_COST.sub(r"\1 · ", summary)


def agent_unnamed(text: str, agent_name: Optional[str], agent_id: Optional[int]) -> str:
    """``text`` with the agent's name as ``agent #<id>``; as it is when the report names no agent by id."""
    if not agent_name or agent_id is None:
        return text
    return text.replace(agent_name, AGENT_CALLED.format(agent_id=agent_id))


__all__ = ["FAILED_TEXT", "FIGURE_LINES", "agent_unnamed", "summary_without_cost", "without_figures"]
