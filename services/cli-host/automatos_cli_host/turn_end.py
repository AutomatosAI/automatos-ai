"""How a session's turn ended, and what the ticket says about it (PRD-253 S0.2).

A preset says how its CLI's turn ends (``presets.TURN_ENDS``):

* ``stop_hook`` — the CLI's own ``Stop`` hook (Claude Code, Codex). The host ends
  the interactive process itself, so an exit before ``Stop`` is a failed turn.
  A Claude Code turn that ends on an API error fires ``StopFailure`` instead
  (``API_ERROR``): the host ends that session too, and the ticket fails with
  the error's own words.
* ``process_exit`` — the CLI exits when its turn is over: a print-mode CLI such as
  ``copilot -p``, and the seed tier, whose stdout is the answer.

A GATED CLI is one whose hooks are the host's policy gate (tiers native, hooks,
proxy). Whatever ends its turn, it has to prove the gate loaded — its
``SessionStart`` hook — or nothing it produced is reported: a gated CLI that ran
without its hooks ran without the gate.

Pure: no I/O and no process handling. ``session.py`` asks; this answers.
"""
from __future__ import annotations

import os
import re
from typing import Any, Mapping, Optional, Tuple

from .hook_shim import NOT_THE_HOST_MARK, UNREACHABLE_MARK
from .presets import REGISTRY, TIER_HOOKS, TIER_NATIVE, TIER_PROXY, TURN_END_PROCESS_EXIT, TURN_END_STOP_HOOK

GATED_TIERS = (TIER_NATIVE, TIER_HOOKS, TIER_PROXY)
NO_SESSION_START = "no_session_start"
# F234: the shim's own deny in the CLI's output — its hooks never reached this host.
HOOKS_CUT_OFF = ("{cli}'s hooks could not reach this Automatos host, so the gate denied every call and no session "
                 "started. Restart the host; if it happens again, the CLI's sandbox is blocking the hook socket. "
                 "Last output:\n{tail}")
# F233: a CLI that could not sign in exits before its hooks load. That is a login
# to fix, not hooks switched off — in the CLIs' own words.
_SIGN_IN_FAILED = re.compile(
    r"no authentication information found|authentication token found but could not be validated"
    r"|authentication required|not logged in|please run /login|invalid api key", re.I)
SIGN_IN_FAILED = "{how} Last output:\n{tail}"
SIGN_IN_HOW = "{cli} could not sign in on this machine. Sign in to it in a terminal, then retry."
# PRD-283 S0.4: headless mode auto-denied a tool without PreToolUse reaching the host (partial-hook failure).
HEADLESS_AUTO_DENIED_RE = re.compile(
    r"a tool required the .* permission that headless mode cannot prompt for, so it was auto-denied", re.I)
PARTIAL_HOOKS_UNREACHABLE = (
    "{cli} ran without its PreToolUse gate reaching this Automatos host (headless mode auto-denied a tool "
    "call without PreToolUse firing), so nothing it produced is reported. Last output:\n{tail}"
)
# F236 (build 6): a command line the CLI's own parser refuses ("error: the argument
# '--resume' cannot be used with '--name'", then its "Usage:" line) is the host's
# mistake, never a hook, a login or a policy on this machine.
USAGE_REFUSED = ("{cli} refused the command line this Automatos host started it with ({what}). That is an "
                 "Automatos bug, not a setting on this machine: report it with this ticket. Last output:\n{tail}")
_COMMANDER_USAGE = ("error: unknown option", "error: option '", "error: missing required argument",
                    "error: too many arguments", "error: -p took ", "error: flag provided but not defined:")
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")
# The process failed before its gate loaded, for a reason its output doesn't name.
EXITED_BEFORE_SESSION = ("{cli} exited (code {code}) before its session started, so its hooks never loaded and "
                         "nothing it did is reported. Last output:\n{tail}")
# A print-mode CLI fires SessionEnd, flushes and exits. One still running this
# long after SessionEnd is terminated; its turn is over all the same.
EXIT_GRACE_AFTER_SESSION_END_SECONDS = 30.0
COMPLETED = "completed"
EXITED_BEFORE_STOP = "exited_before_stop"
UNGATED_EXIT = "ungated_exit"
# F083: the CLI parked its turn at its usage limit and the host ended it;
# ``session._collect`` reports the pause and its reset time.
PARKED_AT_LIMIT = "parked_at_limit"
# Claude Code ends a turn that failed on an API error with its StopFailure hook,
# never Stop (code.claude.com/docs/en/hooks#stopfailure). Without it the session sat
# at its empty prompt until the session timeout. ``error`` is the error type
# (rate_limit, server_error, unknown, ...), ``last_assistant_message`` the error
# text the terminal showed and ``error_details`` more, when Claude Code has it.
API_ERROR = "api_error"
API_ERROR_SAID = "{cli}'s turn ended on an API error, so the host ended the session: {words}\nLast output:\n{tail}"
UNNAMED_API_ERROR = "unknown"


def api_error_words(payload: Mapping[str, Any]) -> str:
    """The API error a StopFailure hook reports, in its own words: the text the
    terminal showed (else the details) with the error type, which is how a
    ``rate_limit`` is read as a usage limit (a pause) rather than a failure."""
    kind = str(payload.get("error") or UNNAMED_API_ERROR)
    said = str(payload.get("last_assistant_message") or payload.get("error_details") or "").strip()
    return f"{said} (error type: {kind})" if said else f"error type: {kind}"


def is_gated(preset: Any) -> bool:
    """The CLI's hooks are the gate, so a session must prove they loaded."""
    return getattr(preset, "tier", None) in GATED_TIERS


def startup_timeout(preset: Any, host_default: float) -> float:
    """The window for the gate's proof (SessionStart): the preset's own, else the host's."""
    own = getattr(preset, "startup_timeout_seconds", None)
    return float(own) if own else float(host_default)


def exit_reason(preset: Any, *, returncode: Optional[int], session_started: bool, stopped: bool) -> str:
    """Why the turn is over once the process has gone — or lingered past its
    SessionEnd (``returncode`` None).

    A hook-driven CLI is ended by the host after ``Stop``, so going first is a
    failed turn. An ungated (seed) CLI's exit IS its turn end. A gated print-mode
    CLI has finished only when its gate loaded, its turn reached ``Stop`` and the
    process did not fail."""
    if preset.turn_end == TURN_END_STOP_HOOK:
        return EXITED_BEFORE_STOP
    if not is_gated(preset):
        return COMPLETED
    if not session_started:
        return UNGATED_EXIT
    if stopped and returncode in (0, None):
        return COMPLETED
    return EXITED_BEFORE_STOP


def _clean_tail(tail: str) -> str:
    return " ".join(_ANSI_ESCAPE_RE.sub(" ", tail or "").split())


def _preset_for_cli(cli: str, preset_id: Optional[str] = None) -> Any:
    if preset_id and preset_id in REGISTRY:
        return REGISTRY[preset_id]
    if cli in REGISTRY:
        return REGISTRY[cli]
    stem = os.path.splitext(os.path.basename(cli))[0].lower()
    if stem in REGISTRY:
        return REGISTRY[stem]
    for preset in REGISTRY.values():
        if preset.binary == cli or preset.binary == stem:
            return preset
    return None


def sign_in_failure(cli: str, tail: str, *, preset_id: Optional[str] = None) -> Optional[str]:
    """The sentence for a CLI that exited because it could not sign in — its own
    preset's how-to — else None."""
    if not _SIGN_IN_FAILED.search(_clean_tail(tail)):
        return None
    probe = getattr(_preset_for_cli(cli, preset_id), "auth_probe", None)
    how = probe.refusal if probe is not None else SIGN_IN_HOW.format(cli=cli)
    return SIGN_IN_FAILED.format(how=how, tail=tail)


def partial_hook_failure(preset: Any, *, pre_tool_use_seen: bool, tail: str) -> bool:
    """True when a gated print-mode CLI auto-denied a tool in headless mode without
    PreToolUse ever reaching this host (PRD-283 D4/S0.4)."""
    if getattr(preset, "turn_end", None) != TURN_END_PROCESS_EXIT or not is_gated(preset) or pre_tool_use_seen:
        return False
    return bool(HEADLESS_AUTO_DENIED_RE.search(_clean_tail(tail)))


def usage_error(tail: str) -> Optional[str]:
    """The CLI's own complaint about its command line, else None: an ``error:`` line
    followed by its ``Usage:`` line (clap: Copilot, Codex), or one of commander's /
    Go flag parser's usage errors (Claude Code, Antigravity). Line by line."""
    cleaned = _ANSI_ESCAPE_RE.sub("", tail or "")
    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    for at, line in enumerate(lines):
        lower = line.lower()
        if lower.startswith("flag provided but not defined:"):
            return line
        if not lower.startswith("error: "):
            continue
        if lower.startswith(_COMMANDER_USAGE) or (at + 1 < len(lines) and lines[at + 1].startswith("Usage:")):
            return line[len("error: "):]
    return None


def cause_in_tail(reason: str, cli: str, tail: str, *, preset_id: Optional[str] = None,
                  partial_hook: bool = False) -> Optional[str]:
    """What the CLI's own output says stopped it before its gate loaded — a command
    line it refused, its hooks unable to reach this host, partial-hook auto-deny,
    or no sign-in — else None. Only then: no tool has run, so the tail is the CLI's own."""
    if reason not in (UNGATED_EXIT, NO_SESSION_START):
        return None
    if reason == UNGATED_EXIT and partial_hook:
        return PARTIAL_HOOKS_UNREACHABLE.format(cli=cli, tail=tail)
    refused = usage_error(tail)
    if refused:
        return USAGE_REFUSED.format(cli=cli, what=refused, tail=tail)
    flat = _clean_tail(tail)          # a terminal wraps long lines mid-phrase
    if any(mark in flat for mark in (UNREACHABLE_MARK, NOT_THE_HOST_MARK)):
        return HOOKS_CUT_OFF.format(cli=cli, tail=tail)
    if reason == UNGATED_EXIT and HEADLESS_AUTO_DENIED_RE.search(flat):
        return PARTIAL_HOOKS_UNREACHABLE.format(cli=cli, tail=tail)
    return sign_in_failure(cli, tail, preset_id=preset_id)


def describe(reason: str, *, cli: str, returncode: Optional[int], tail: str, startup_window: float,
             session_timeout: float, stopped_by_host: Optional[str],
             failure: Optional[str] = None, preset_id: Optional[str] = None,
             partial_hook: bool = False) -> Tuple[str, Optional[str]]:
    """The ticket's status and, unless it succeeded, the sentence that says why.
    ``failure`` is the API error that ended the turn (``api_error_words``)."""
    if reason == COMPLETED:
        return "success", None
    cause = cause_in_tail(reason, cli, tail, preset_id=preset_id, partial_hook=partial_hook)
    if cause:
        return "error", cause
    if reason == "cancelled":
        # F015: the operator did not cancel it — the machine stopped serving it.
        return ("host_stopped", stopped_by_host) if stopped_by_host else ("cancelled", "cancelled by the operator")
    if reason == "timeout":
        return "error", f"session exceeded {int(session_timeout)} s"
    if reason == PARKED_AT_LIMIT:
        return "error", f"{cli} stopped at its usage limit. Last output:\n{tail}"
    if reason == API_ERROR:
        return "error", API_ERROR_SAID.format(cli=cli, words=failure or api_error_words({}), tail=tail)
    if reason == NO_SESSION_START:
        return "error", (
            f"{cli} did not start a session within {int(startup_window)} s — "
            f"it is probably showing a login screen or a dialog. Run `{cli}` in that directory once "
            f"and log in, then retry. Last output:\n{tail}"
        )
    if reason == UNGATED_EXIT and returncode not in (0, None):
        return "error", EXITED_BEFORE_SESSION.format(cli=cli, code=returncode, tail=tail)
    if reason == UNGATED_EXIT:
        # It ran a whole turn and exited cleanly, yet no hook ever fired.
        return "error", (
            f"{cli} ran without Automatos' gate — no SessionStart hook arrived, so nothing it produced is "
            "reported. Something switched its hooks off: a repository setting or an organisation policy. "
            f"Last output:\n{tail}"
        )
    return "error", f"{cli} exited (code {returncode}) before finishing the turn. Last output:\n{tail}"


__all__ = [
    "API_ERROR", "API_ERROR_SAID", "COMPLETED", "EXITED_BEFORE_STOP", "EXIT_GRACE_AFTER_SESSION_END_SECONDS",
    "GATED_TIERS", "HEADLESS_AUTO_DENIED_RE", "PARTIAL_HOOKS_UNREACHABLE", "UNGATED_EXIT",
    "EXITED_BEFORE_SESSION", "HOOKS_CUT_OFF", "NO_SESSION_START", "PARKED_AT_LIMIT", "USAGE_REFUSED", "cause_in_tail",
    "api_error_words", "describe", "exit_reason", "is_gated", "partial_hook_failure", "sign_in_failure",
    "startup_timeout", "usage_error",
]
