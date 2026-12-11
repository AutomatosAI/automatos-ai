"""PRD-299 Wave 3 (onboarding): what a server key holding ``onboarding:read`` reads through
``platform_get_intake_status``, and what a key's scan answers (``platform_scan_business_site``).

The tool reads one business site scan of the caller's workspace by its id (``handlers_intake``; another
workspace's id answers as one that does not exist). On a server key's turn the key reads the scan's state and
counts, and nothing else:

- its id, its stage when it is one the scan writes (``KNOWN_STAGES``), its domain, its archetype and the company
  name the scan found (each when it is text);
- its page counts: the pages the site's map found and the pages picked to read (each when it is a whole number).

- with ``include_profile``, the business profile by its documented names (``intake_profile_key_view``).

Not in a key's answer: the scan's stored notes and its quality list (``quality_findings``). They hold what
each page's read, the model and the pipeline answered, kept as raised (a failed page's error, a failed
pipeline's message). A failed scan reads ``SCAN_FAILED`` in their place (R1). A key's own scan, when it does not start, reads ``SCAN_NOT_STARTED``
and the detail stays in the log.

Any other turn (a person's, an agent's, a room's) reads the answer exactly as before. Pure: a new dict, built from
the one given.
"""
from __future__ import annotations

import functools
from typing import Any, Awaitable, Callable, Dict, Mapping

Handler = Callable[..., Awaitable[Dict[str, Any]]]

DATA = "data"
STAGE = "stage"
FAILED_STAGE = "failed"
# The stages the wizard and the tool's pipeline write (core/models/business_profiles.py, api/wizard.py).
KNOWN_STAGES = frozenset({"started", "scanning", "scanned", "scraping", "profiled", "planned", FAILED_STAGE})
TEXT_FIELDS = ("profile_id", "domain", "archetype", "company_name")
COUNT_FIELDS = ("pages_found", "pages_selected")
FAILURE = "failure"
PROFILE = "profile"  # the business profile, given on include_profile (intake_profile_key_view)
SCAN_FAILED = "The scan failed. Its reason is not given to a server key."
SCAN_NOT_STARTED = "The scan could not be started. Its reason is not given to a server key."


def _on_a_keys_turn() -> bool:
    """The turn is a server key's (PRD-299)."""
    from core.security.surface import server_key_turn

    return server_key_turn()


def _a_count(value: Any) -> bool:
    """A page count as the summary gives it: a whole number, never a flag."""
    return isinstance(value, int) and not isinstance(value, bool)


def scan_as_a_key_reads_it(summary: Mapping[str, Any]) -> Dict[str, Any]:
    """``summary`` (one scan, as ``handlers_intake`` summarises it) narrowed to its state and counts."""
    stage = summary.get(STAGE)
    narrowed: Dict[str, Any] = {field: summary[field] for field in TEXT_FIELDS if isinstance(summary.get(field), str)}
    narrowed.update({field: summary[field] for field in COUNT_FIELDS if _a_count(summary.get(field))})
    if stage in KNOWN_STAGES:
        narrowed[STAGE] = stage
    if stage == FAILED_STAGE:
        narrowed[FAILURE] = SCAN_FAILED
    if isinstance(summary.get(PROFILE), Mapping):  # PRD-299 W4: include_profile, by its documented names
        from modules.tools.discovery.intake_profile_key_view import profile_as_a_key_reads_it

        narrowed[PROFILE] = profile_as_a_key_reads_it(summary[PROFILE])
    return narrowed


def intake_status_as_a_key_reads_it(answer: Any) -> Any:
    """``answer`` (``platform_get_intake_status``'s) as this turn reads it: on a server key's turn, the scan's
    state and counts (see the module); on any other turn, ``answer`` itself."""
    if not _on_a_keys_turn() or not isinstance(answer, Mapping) or answer.get("success") is not True:
        return answer
    data = answer.get(DATA)
    if not isinstance(data, Mapping):
        return {"success": True, DATA: {}}
    from modules.tools.discovery.intake_profile_key_view import outside_text_mark

    narrowed = scan_as_a_key_reads_it(data)
    return {**answer, DATA: narrowed, **outside_text_mark(narrowed)}


def scan_answer_as_a_key_reads_it(answer: Any) -> Any:
    """``answer`` (``platform_scan_business_site``'s) as this turn reads it: on a server key's turn, a scan that
    did not start reads ``SCAN_NOT_STARTED``; on any other turn, and for a scan that started, ``answer`` itself."""
    if not _on_a_keys_turn() or not isinstance(answer, Mapping) or answer.get("success") is True:
        return answer
    return {"success": False, "error": SCAN_NOT_STARTED}


def read_as_a_key_reads_it(handler: Handler) -> Handler:
    """Wrap ``handler`` (the intake status read) so its answer is read by ``intake_status_as_a_key_reads_it``."""
    @functools.wraps(handler)
    async def wrapped(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        return intake_status_as_a_key_reads_it(await handler(db, workspace_id, params))
    return wrapped


__all__ = ["KNOWN_STAGES", "SCAN_FAILED", "SCAN_NOT_STARTED", "intake_status_as_a_key_reads_it",
           "read_as_a_key_reads_it", "scan_answer_as_a_key_reads_it", "scan_as_a_key_reads_it"]
