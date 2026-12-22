"""PRD-299 Wave 3 (US-301): a server key's rule for each call on the workspace's volume.

Every call a key makes on the volume waits for a person (``WAITS_FOR_A_PERSON``), the reads too. Before its
approval is raised the call is put to the rule here (``key_pre_ask.RULE_HOMES``), so nobody is asked about a
call that cannot run, and the lane puts it to the same rule again on the run after the yes. The rule reads the
call's parameters and the install's settings, never the worker or the database, so it reads nothing of any
workspace; a web address it names is put to core's outbound address check (``core.security.web_access``),
which looks the name up, off the event loop and bounded.

The rule narrows what a key can ask for; it does not decide what is safe to run. A shell command or git's
arguments can still say more than the rule reads, so the guard is the person's yes on the card, which shows
the whole call. What a key's call may name, mirroring what the worker and ``core/workspace_client.py`` accept:

- every parameter the handler requires is there, of the right type and within a bound (the bounds below);
- a path is relative to the workspace root: never absolute (``/``, ``\\``, ``~`` or a drive), never stepping out
  with ``..``, never naming a file the worker keeps to itself (``HIDDEN_NAMES``, the worker's
  ``workspace_manager.SENSITIVE_NAMES``), and for a read never one the install serves from another workspace's
  folder (``core/local_projects_mount.py``);
- a command, and git's arguments, are one line and name only paths inside the workspace by the same rule; a
  command holds none of the characters the shell expands (``SHELL_EXPANSION_CHARACTERS``: a variable, a
  wildcard, a brace list, an escape or a command inside it), git's arguments chain no other command
  (``GIT_SHELL_CHARACTERS``) and pass none of git's options that run a program, read or write outside the
  workspace or change git's own settings (``GIT_REFUSED_OPTIONS``), and a clone names an ``https`` address
  that core's outbound check lets this install reach;
- ``workspace_get_public_url`` names an image the handler publishes (by its file type);
- ``workspace_html_to_png`` draws a page of this workspace (``.html`` or ``.htm``, by its path or its
  ``file://`` address) or a web page that core's outbound check lets this install reach, never one on its own
  network.

Each refusal is one plain sentence. A rule that fails is logged and refuses (``RULE_UNREAD``).
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any, Callable, Dict, Iterable, Mapping, Optional
from urllib.parse import unquote, urlparse

from core.security.web_access import resolve_outbound_async

logger = logging.getLogger(__name__)

Said = Optional[str]
Check = Callable[[], Said]

READ_FILE, WRITE_FILE, LIST_DIR, GREP = ("workspace_read_file", "workspace_write_file", "workspace_list_dir",
                                         "workspace_grep")
EXEC, GIT, HTML_TO_PNG, PUBLIC_URL = ("workspace_exec", "workspace_git", "workspace_html_to_png",
                                      "workspace_get_public_url")

MAX_PATH_CHARS = 512
MAX_COMMAND_CHARS = 1000
MAX_GIT_ARGS_CHARS = 500
MAX_PATTERN_CHARS = 500
MAX_INCLUDE_CHARS = 200
MAX_WAIT_FOR_CHARS = 200
MAX_URL_CHARS = 1000
MAX_GREP_RESULTS = 200  # the worker's own cap (worker_routes_files.grep_handler)
MAX_EXEC_TIMEOUT_S = 300  # the worker's own cap (worker_routes_tools.exec_handler)
MAX_VIEWPORT_PX = 4096  # the worker's _MAX_VIEWPORT_DIM
WORKER_BODY_LIMIT_BYTES = 1024 ** 2  # worker_http.MAX_BODY_BYTES: a request body this size or larger is refused
# The worker's workspace_manager.SENSITIVE_NAMES and SENSITIVE_PREFIXES: no file route serves them.
HIDDEN_NAMES = frozenset({".ssh", ".gitconfig", ".aws", ".gcp", ".workspace_meta.json", ".canvas"})
HIDDEN_PREFIXES = (".task_env_",)
# The operations the worker's git route runs (worker_routes_tools.git_handler).
GIT_OPERATIONS = frozenset({"clone", "status", "diff", "add", "commit", "push", "pull", "log", "branch",
                            "checkout", "stash", "show", "blame", "fetch"})
CLONE = "clone"
GIT_SHELL_CHARACTERS = frozenset(";&|<>$`\n\r\x00")
# Git options a key's arguments never pass, as a word or the start of one: each runs a program, reads or writes
# a file outside the workspace, or changes git's own settings.
GIT_REFUSED_OPTIONS = ("-c", "--config", "--config-env", "--upload-pack", "--receive-pack", "--exec", "--output",
                       "--no-index", "--git-dir", "--work-tree")
# What the shell reads in a word before it runs a command: a variable, a wildcard, a brace list, an escape and a
# command inside it.
SHELL_EXPANSION_CHARACTERS = frozenset("$*?[\\{}`")
SHELL_QUOTES = re.compile(r"['\"\\]")  # what the shell drops from a word as it reads it
ONE_LINE_BREAKERS = ("\n", "\r", "`", "\x00")
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".gif", ".webp")
PAGE_SUFFIXES = (".html", ".htm")
FILE_SCHEME = "file://"
WEB_SCHEMES = ("http", "https")
CLONE_SCHEMES = ("https",)
WORKSPACE_MOUNT = "/workspaces/{workspace_id}/"
OUTBOUND_PURPOSE = "fetch"  # the purpose web access reads a page for (handlers_web)
FILE_ADDRESS = "file:"
_PARTS = re.compile(r"[\\/]")
_TOKENS = re.compile(r"[\s;&|<>()'\"=,]+")
_DRIVE = re.compile(r"^[A-Za-z]:")

REQUIRED = "The call's '{name}' is required."
NOT_TEXT = "The call's '{name}' must be text."
TOO_LONG = "The call's '{name}' is at most {limit:,} characters."
NOT_RELATIVE = "The call's '{name}' must be a path relative to the workspace root, not an absolute one."
CLIMBS_OUT = "The call's '{name}' may not step out of the workspace with '..'."
HIDDEN = "The call's '{name}' names a file the workspace keeps to itself, which no call reads or changes."
ELSEWHERE = "The call's '{name}' is read from another workspace's folder, which a server key does not read."
ONE_LINE = "The call's '{name}' must be one line, with no backticks or null characters."
WHOLE_NUMBER = "The call's '{name}' must be a whole number from {low:,} to {high:,}."
TRUE_OR_FALSE = "The call's '{name}' must be true or false."
COMMAND_PATHS = "The call's '{name}' may name only paths inside the workspace, relative to its root."
SHELL_EXPANSION = ("A command may not hold any of the characters $ * ? [ \\ { } or a backtick, which the shell "
                   "would expand before it runs.")
NO_FILE_ADDRESSES = "The call's '{name}' may not name a file:// address."
GIT_OPERATION = "The call's 'operation' must be one of the git operations the workspace runs: {ops}."
GIT_ONE_COMMAND = "The call's 'args' are git's own, with none of the characters ; & | < > $ that start another command."
GIT_OPTION = ("The call's 'args' may not pass any of git's options " + ", ".join(GIT_REFUSED_OPTIONS)
              + ", which run a program, reach outside the workspace or change git's settings.")
CLONE_ADDRESS = "A clone names the repository's https address on the internet in 'args', with no user name or password."
NOT_AN_IMAGE = "Only an image is made public: the call's 'path' must end in .png, .jpg, .jpeg, .gif or .webp."
TOO_LARGE = "The file is too large to write in one call: a write's request is under {limit:,} bytes."
VIEWPORT = "The call's 'viewport' must be an object with 'w' and 'h', each a whole number from 1 to {high:,}."
NOT_A_PAGE = "The call's 'url' must be an .html or .htm page of this workspace, or a web page on the internet."
NOT_THIS_WORKSPACE = "The call's 'url' may name a file:// page of this workspace only."
LOCAL_ADDRESS = ("The call's '{name}' must be an address on the internet that this install may reach, not one on "
                 "its own network.")
WEB_ADDRESS = "The call's '{name}' must be an {schemes} address with a host and no user name or password."
NOT_AN_OBJECT = "The call's parameters must be an object of named values."
RULE_UNREAD = "This call could not be checked just now, so nothing was asked. Try again later."


def _first(*checks: Check) -> Said:
    """The first refusal the checks give, in order; None when every one passes."""
    for check in checks:
        said = check()
        if said:
            return said
    return None


def is_hidden_name(name: str) -> bool:
    """A file or folder name no file route of the worker serves (its ``is_sensitive_name``), in any case."""
    folded = name.lower()
    return folded in HIDDEN_NAMES or folded.startswith(HIDDEN_PREFIXES)


def names_a_hidden_file(path: str) -> bool:
    """Whether any step of ``path`` is a name the worker keeps to itself."""
    return any(is_hidden_name(part) for part in _PARTS.split(path))


def _text(params: Mapping[str, Any], name: str, limit: Optional[int] = None, *, required: bool = False,
          blank_ok: bool = False, one_line: bool = False) -> Said:
    """A text parameter: present when ``required``, text, within ``limit``, one line when ``one_line``."""
    value = params.get(name)
    if value is None:
        return REQUIRED.format(name=name) if required else None
    if not isinstance(value, str):
        return NOT_TEXT.format(name=name)
    if not value.strip() and not blank_ok:
        return REQUIRED.format(name=name) if required else None
    if limit is not None and len(value) > limit:
        return TOO_LONG.format(name=name, limit=limit)
    breakers = ONE_LINE_BREAKERS if one_line else ("\x00",)
    return ONE_LINE.format(name=name) if any(ch in value for ch in breakers) else None


def _whole(params: Mapping[str, Any], name: str, low: int, high: int) -> Said:
    """An optional whole-number parameter within ``low`` and ``high``."""
    value = params.get(name)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        return WHOLE_NUMBER.format(name=name, low=low, high=high)
    return None


def _flag(params: Mapping[str, Any], name: str) -> Said:
    value = params.get(name)
    return None if value is None or isinstance(value, bool) else TRUE_OR_FALSE.format(name=name)


def _place(path: str, name: str) -> Said:
    """Where a relative path points: inside the workspace, and at nothing the worker keeps to itself."""
    if path.startswith(("/", "\\", "~")) or _DRIVE.match(path):
        return NOT_RELATIVE.format(name=name)
    parts = _PARTS.split(path)
    if ".." in parts:
        return CLIMBS_OUT.format(name=name)
    return HIDDEN.format(name=name) if any(is_hidden_name(part) for part in parts) else None


def _read_elsewhere(path: str, name: str, workspace_id: Any) -> Said:
    """A read the install serves from another workspace's folder (the local projects mount)."""
    from core.local_projects_mount import worker_workspace_for
    from modules.tools.execution.worker_read_paths import as_the_worker_reads

    sent = as_the_worker_reads(path, workspace_id)
    return ELSEWHERE.format(name=name) if worker_workspace_for(workspace_id, sent) != str(workspace_id) else None


def _path(params: Mapping[str, Any], name: str, workspace_id: Any, *, required: bool, reads: bool) -> Said:
    """A path parameter: text within ``MAX_PATH_CHARS``, relative, inside the workspace, and for a read served
    from this workspace's own folder."""
    said = _text(params, name, MAX_PATH_CHARS, required=required, one_line=True)
    value = params.get(name)
    if said or not isinstance(value, str) or not value.strip():
        return said
    path = value.strip()
    return _first(lambda: _place(path, name),
                  lambda: _read_elsewhere(path, name, workspace_id) if reads else None)


def _token(token: str, name: str) -> Said:
    """One word of a command or of git's arguments: no absolute path, no step out, no hidden name."""
    if token.startswith(("/", "~")):
        return COMMAND_PATHS.format(name=name)
    parts = _PARTS.split(token)
    if ".." in parts:
        return CLIMBS_OUT.format(name=name)
    return HIDDEN.format(name=name) if any(is_hidden_name(part) for part in parts) else None


def _words(text: str, name: str) -> Said:
    """A command's (or git's arguments') words, each held to ``_token``; no file:// address among them."""
    if FILE_ADDRESS in text.lower():
        return NO_FILE_ADDRESSES.format(name=name)
    for token in _TOKENS.split(text):
        said = _token(token, name) if token else None
        if said:
            return said
    return None


def _web_address(address: str, name: str, schemes: Iterable[str]) -> Said:
    """The form of an address on the internet: one of ``schemes``, a host and no credentials in it. Where it
    points is core's outbound check's to say (``address_refusal``)."""
    allowed = tuple(schemes)
    try:
        parsed = urlparse(address)
    except ValueError:
        return WEB_ADDRESS.format(name=name, schemes=" or ".join(allowed))
    plain = parsed.scheme in allowed and parsed.hostname and not (parsed.username or parsed.password)
    if not plain or any(ch.isspace() for ch in address):
        return WEB_ADDRESS.format(name=name, schemes=" or ".join(allowed))
    return None


def _page_path(inner: str) -> Said:
    """A page of the workspace, by its path from the root (before any query or fragment)."""
    path = unquote(inner.split("?", 1)[0].split("#", 1)[0])
    if not path.lower().endswith(PAGE_SUFFIXES):
        return NOT_A_PAGE
    return _place(path, "url")


def _page(url: str, workspace_id: Any) -> Said:
    """What ``workspace_html_to_png`` draws: a page of this workspace, or a web page on the internet."""
    address = url.strip()
    if address.lower().startswith(FILE_SCHEME):
        mount = WORKSPACE_MOUNT.format(workspace_id=workspace_id)
        path = urlparse(address).path
        return _page_path(path[len(mount):]) if path.startswith(mount) else NOT_THIS_WORKSPACE
    if "://" in address:
        return _web_address(address, "url", WEB_SCHEMES)
    return _page_path(address)


def _viewport(value: Any) -> Said:
    said = VIEWPORT.format(high=MAX_VIEWPORT_PX)
    if not isinstance(value, dict):
        return said
    sides = [value.get("w"), value.get("h")]
    fits = all(isinstance(v, int) and not isinstance(v, bool) and 1 <= v <= MAX_VIEWPORT_PX for v in sides)
    return None if fits else said


def _body_size(params: Mapping[str, Any]) -> Said:
    """A write's request as the client sends it stays under the worker's body limit."""
    body = json.dumps({"path": params.get("path"), "content": params.get("content")})
    size = len(body.encode("utf-8"))
    return TOO_LARGE.format(limit=WORKER_BODY_LIMIT_BYTES) if size >= WORKER_BODY_LIMIT_BYTES else None


def _a_refused_option(word: str) -> bool:
    return word.startswith(GIT_REFUSED_OPTIONS)


def _git_options(text: str) -> Said:
    """None unless a word of git's arguments, read as the shell reads it (its quotes and escapes dropped),
    is or starts with one of ``GIT_REFUSED_OPTIONS``."""
    words = _TOKENS.split(SHELL_QUOTES.sub("", text))
    return GIT_OPTION if any(_a_refused_option(word) for word in words if word) else None


def _git_args(operation: Any, args: Any) -> Said:
    """Git's arguments: a clone's https address; any other operation's words, chaining no other command and
    passing none of the refused options."""
    text = args.strip() if isinstance(args, str) else ""
    if operation == CLONE:
        return CLONE_ADDRESS if not text or _web_address(text, "args", CLONE_SCHEMES) else None
    if not text:
        return None
    if GIT_SHELL_CHARACTERS & set(text):
        return GIT_ONE_COMMAND
    return _git_options(text) or _words(text, "args")


def _operation(value: Any) -> Said:
    if isinstance(value, str) and value in GIT_OPERATIONS:
        return None
    return GIT_OPERATION.format(ops=", ".join(sorted(GIT_OPERATIONS)))


def _command(command: str) -> Said:
    if SHELL_EXPANSION_CHARACTERS & set(command):
        return SHELL_EXPANSION
    return _words(command, "command")


def _image(path: Any) -> Said:
    return None if str(path or "").strip().lower().endswith(IMAGE_SUFFIXES) else NOT_AN_IMAGE


Rule = Callable[[Any, Mapping[str, Any]], Said]


def _read_file(ws: Any, p: Mapping[str, Any]) -> Said:
    return _path(p, "path", ws, required=True, reads=True)


def _list_dir(ws: Any, p: Mapping[str, Any]) -> Said:
    return _path(p, "path", ws, required=False, reads=True)


def _grep(ws: Any, p: Mapping[str, Any]) -> Said:
    return _first(lambda: _text(p, "pattern", MAX_PATTERN_CHARS, required=True, one_line=True),
                  lambda: _path(p, "path", ws, required=False, reads=True),
                  lambda: _text(p, "include", MAX_INCLUDE_CHARS, one_line=True),
                  lambda: _whole(p, "max_results", 1, MAX_GREP_RESULTS))


def _write_file(ws: Any, p: Mapping[str, Any]) -> Said:
    return _first(lambda: _path(p, "path", ws, required=True, reads=False),
                  lambda: _text(p, "content", required=True, blank_ok=True),
                  lambda: _body_size(p))


def _exec(ws: Any, p: Mapping[str, Any]) -> Said:
    return _first(lambda: _text(p, "command", MAX_COMMAND_CHARS, required=True, one_line=True),
                  lambda: _command(p["command"]),
                  lambda: _path(p, "cwd", ws, required=False, reads=False),
                  lambda: _whole(p, "timeout", 1, MAX_EXEC_TIMEOUT_S))


def _git(ws: Any, p: Mapping[str, Any]) -> Said:
    return _first(lambda: _operation(p.get("operation")),
                  lambda: _text(p, "args", MAX_GIT_ARGS_CHARS, one_line=True),
                  lambda: _git_args(p.get("operation"), p.get("args")),
                  lambda: _path(p, "cwd", ws, required=False, reads=False))


def _html_to_png(ws: Any, p: Mapping[str, Any]) -> Said:
    return _first(lambda: _text(p, "url", MAX_URL_CHARS, required=True, one_line=True),
                  lambda: _page(p["url"], ws),
                  lambda: _path(p, "output_path", ws, required=True, reads=False),
                  lambda: _viewport(p.get("viewport")),
                  lambda: _text(p, "wait_for", MAX_WAIT_FOR_CHARS, one_line=True),
                  lambda: _flag(p, "full_page"))


def _public_url(ws: Any, p: Mapping[str, Any]) -> Said:
    return _first(lambda: _path(p, "path", ws, required=True, reads=True),
                  lambda: _image(p.get("path")))


RULES: Mapping[str, Rule] = {
    READ_FILE: _read_file, LIST_DIR: _list_dir, GREP: _grep, WRITE_FILE: _write_file,
    EXEC: _exec, GIT: _git, HTML_TO_PNG: _html_to_png, PUBLIC_URL: _public_url,
}


def refusal_of(workspace_id: Any, action: str, params: Any) -> Said:
    """The sentence a key's call of ``action`` is refused with, or None when it may go on (to be asked
    about, or after the yes to run). Fails closed: a rule that cannot be read refuses."""
    rule = RULES.get(action)
    if rule is None:
        return None
    if not isinstance(params, dict):
        return NOT_AN_OBJECT
    try:
        return rule(workspace_id, params)
    except Exception:  # noqa: BLE001 — logged, and the call is refused in a plain sentence
        logger.exception("[workspace-key-rules] could not check %s for a key; refused", action)
        return RULE_UNREAD


def _web_target(action: str, params: Mapping[str, Any]) -> Optional[tuple]:
    """The web address a call that passed ``refusal_of`` reaches, with the parameter that names it: a clone's
    repository, or a page drawn from the web; None for any other call."""
    if action == GIT and params.get("operation") == CLONE:
        return str(params.get("args") or "").strip(), "args"
    if action == HTML_TO_PNG:
        url = str(params.get("url") or "").strip()
        scheme = url.split("://", 1)[0].lower() if "://" in url else ""
        return (url, "url") if scheme in WEB_SCHEMES else None
    return None


async def address_refusal(action: str, params: Mapping[str, Any]) -> Said:
    """The refusal of a web address this install may not reach, by core's outbound check (the one web access
    uses: every address the name resolves to is checked, and the operator's deny list applies); None when it
    may be reached, or the call names none. The check is the address's alone: the web access switch is not
    read. Fails closed: a check that cannot be made refuses."""
    target = _web_target(action, params)
    if target is None:
        return None
    address, name = target
    try:
        checked = await resolve_outbound_async(address, purpose=OUTBOUND_PURPOSE, enforce_switch=False)
    except Exception:  # noqa: BLE001 — logged, and the call is refused in a plain sentence
        logger.exception("[workspace-key-rules] could not check the address of %s for a key; refused", action)
        return RULE_UNREAD
    return None if checked.ok else LOCAL_ADDRESS.format(name=name)


async def key_rule(db: Any, workspace_id: Any, action: str, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """PRD-299 Wave 3: the rule of a server key's call on the workspace's volume (``key_pre_ask.RULE_HOMES``):
    None when it may go on to be asked about, or the refusal that is the call's answer. ``db`` is not read."""
    said = refusal_of(workspace_id, action, params) or await address_refusal(action, params)
    return {"success": False, "error": said} if said else None


def without_hidden_files(result: Any) -> Any:
    """A search's answer less any match in a file the worker keeps to itself (a search of a folder reads
    every file under it); the count is of what is left. Any other answer as it is."""
    matches = result.get("matches") if isinstance(result, dict) else None
    if not isinstance(matches, list):
        return result
    kept = [m for m in matches if isinstance(m, dict) and not names_a_hidden_file(str(m.get("file") or ""))]
    if len(kept) == len(matches):
        return result
    return {**result, "matches": kept, "total": len(kept)}


__all__ = ["GIT_OPERATIONS", "GIT_REFUSED_OPTIONS", "HIDDEN_NAMES", "MAX_COMMAND_CHARS", "MAX_GIT_ARGS_CHARS",
           "MAX_PATH_CHARS", "MAX_PATTERN_CHARS", "MAX_URL_CHARS", "RULES", "SHELL_EXPANSION_CHARACTERS",
           "address_refusal", "is_hidden_name", "key_rule", "names_a_hidden_file", "refusal_of",
           "without_hidden_files"]
