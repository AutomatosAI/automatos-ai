"""PRD-299 Wave 3 (US-301): what the card of a server key's call on the workspace's volume shows the person who
decides it.

Every call a key makes on the volume waits for a person, and a card that hides what it approves is worthless.
So each card names what the call does: the command and where it runs, the git operation and its arguments,
the search and where, the folder or file read, the file written, the page drawn and where the picture goes.
``workspace_get_public_url``'s card is ``exec_workspace``'s own.

Each value is shown quoted and whole up to ``CARD_TEXT_CHARS``, which is at least every bound a key's call is
held to (``workspace_key_rules``). A written file's text is the one value that may be longer: its card gives
its size in bytes and characters and its SHA-256, and shows the whole text when it is at most twice
``CONTENT_SHOWN_CHARS`` long; otherwise its first and its last ``CONTENT_SHOWN_CHARS`` characters, and says in
plain words how many characters between them are not shown. What a key may write is not capped by the card.

Stdlib only at import: ``exec_workspace`` loads this beside it.
"""
from __future__ import annotations

import hashlib
from typing import Any, Callable, Dict, Mapping

CARD_TEXT_CHARS = 1000
CONTENT_SHOWN_CHARS = 300  # of a written file's text, shown from its start and from its end
TEXT_ENCODING = "utf-8"
CUT = " (cut here: {total:,} characters in all)"
DEFAULT_EXEC_TIMEOUT_S = 120  # the handler's own default (exec_workspace)
DEFAULT_GREP_RESULTS = 50  # the handler's own default
REPO_FOLDER = "the first repository folder under 'repos/' (the workspace root when there is none)"
PNG = ".png"
WEB_PREFIXES = ("http://", "https://")

Card = Callable[[Dict[str, Any]], str]


def _quoted(value: Any, limit: int = CARD_TEXT_CHARS) -> str:
    """``value`` quoted, its first ``limit`` characters; saying so when it was cut."""
    text = "" if value is None else str(value)
    shown = repr(text[:limit])
    return shown + CUT.format(total=len(text)) if len(text) > limit else shown


def _where(params: Mapping[str, Any]) -> str:
    cwd = params.get("cwd")
    return f"in {_quoted(cwd)}" if isinstance(cwd, str) and cwd.strip() else f"in {REPO_FOLDER}"


def _exec_card(params: Dict[str, Any]) -> str:
    timeout = params.get("timeout") or DEFAULT_EXEC_TIMEOUT_S
    return f": run the command {_quoted(params.get('command'))} {_where(params)}, stopped after {timeout} seconds"


def _git_card(params: Dict[str, Any]) -> str:
    operation, args = params.get("operation"), params.get("args") or ""
    if operation == "clone":
        return f": git clone {_quoted(args)} into a folder under 'repos/'"
    shown = f" with the arguments {_quoted(args)}" if str(args).strip() else " with no arguments"
    return f": git {_quoted(operation)}{shown} {_where(params)}"


def _grep_card(params: Dict[str, Any]) -> str:
    include = params.get("include")
    files = f", in files matching {_quoted(include)}" if include else ""
    most = params.get("max_results") or DEFAULT_GREP_RESULTS
    return (f": search for {_quoted(params.get('pattern'))} under {_quoted(params.get('path') or '.')}{files},"
            f" up to {most} matches")


def _list_dir_card(params: Dict[str, Any]) -> str:
    return f": list the folder {_quoted(params.get('path') or '.')}"


def _read_file_card(params: Dict[str, Any]) -> str:
    return f": read the file {_quoted(params.get('path'))}"


def _shown_text(text: str) -> str:
    """A written file's text on its card: whole when short, else its start and its end, saying how much of
    the middle is not shown."""
    if len(text) <= 2 * CONTENT_SHOWN_CHARS:
        return f"the whole text {text!r}"
    hidden = len(text) - 2 * CONTENT_SHOWN_CHARS
    return (f"beginning {text[:CONTENT_SHOWN_CHARS]!r} and ending {text[-CONTENT_SHOWN_CHARS:]!r}; the"
            f" {hidden:,} characters between them are not shown")


def _write_file_card(params: Dict[str, Any]) -> str:
    content = params.get("content")
    text = content if isinstance(content, str) else ""
    body = text.encode(TEXT_ENCODING, "replace")
    digest = hashlib.sha256(body).hexdigest()
    return (f": write the file {_quoted(params.get('path'))} ({len(body):,} bytes, {len(text):,} characters,"
            f" SHA-256 {digest}; a file already there is replaced), {_shown_text(text)}")


def _output(params: Mapping[str, Any]) -> str:
    """Where the picture is saved, as the handler saves it (it adds .png when the name lacks it)."""
    out = str(params.get("output_path") or "").strip()
    return out if out.lower().endswith(PNG) else out.rstrip(".") + PNG


def _html_to_png_card(params: Dict[str, Any]) -> str:
    url = str(params.get("url") or "").strip()
    page = (f"the web page {_quoted(url)}, fetched from the internet by the workspace's browser"
            if url.lower().startswith(WEB_PREFIXES) else f"the workspace page {_quoted(url)}")
    viewport = params.get("viewport") if isinstance(params.get("viewport"), dict) else {}
    whole = ", the whole page" if params.get("full_page") else ""
    return (f": draw {page} at {viewport.get('w')}x{viewport.get('h')} pixels{whole}, saved as"
            f" {_quoted(_output(params))} and listed as a Deliverable")


KEY_CARD_SUBJECTS: Mapping[str, Card] = {
    "workspace_exec": _exec_card,
    "workspace_git": _git_card,
    "workspace_grep": _grep_card,
    "workspace_list_dir": _list_dir_card,
    "workspace_read_file": _read_file_card,
    "workspace_write_file": _write_file_card,
    "workspace_html_to_png": _html_to_png_card,
}

__all__ = ["CARD_TEXT_CHARS", "CONTENT_SHOWN_CHARS", "CUT", "KEY_CARD_SUBJECTS"]
