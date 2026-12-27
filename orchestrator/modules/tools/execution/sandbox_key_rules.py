"""PRD-299 Wave 3: a server key's coding sandbox call, put to the key's rule before anyone is asked.

On a server key's turn every coding sandbox action waits for a person (``key_asks.a_key_must_ask``: the
reads are on ``WAITS_FOR_A_PERSON`` too). ``key_pre_ask`` puts the call to ``key_rule`` first, and a refusal
here is the call's answer: no approval is raised, and nobody is asked about a call that could not run.

The rule refuses a call:

- in an edition that does not allow coding sandboxes (the lane's own sentence);
- whose parameters are missing or malformed, read as the sandbox lane and its manager read them, with the
  bounds a card can show in full (a command, the paths of a read); a sync's ``base_ref`` and ``branch_name``
  are git refs: letters, digits, '.', '_', '/' and '-' only, never starting with '-' and never holding '..';
- naming a git connection (``credential_id``) that is not one of the key's workspace;
- naming a session that is not the key's: one of another workspace, of an agent, a person or another key,
  or one that does not exist, each answered the same way, as not found. A key's session is the one its
  create recorded for it (``user_id`` holds the key's principal, server-set; a key's call has no person);
- naming a session that can no longer do what is asked (no longer active, or with no repository to sync).

Its reads are of the key's workspace only, cheap, and off the event loop. Any error refuses (fail closed).
The rule runs on every call of a key's, the granted run's included, so the run after the yes is held to it
as well.
"""
from __future__ import annotations

import logging
import re
import shlex
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Mapping, NamedTuple, Optional, Tuple
from uuid import UUID

from starlette.concurrency import run_in_threadpool

from core import editions
from services.git_proxy.grants import validate_branch_prefix, validate_repo_slug
from services.sandbox.protocol import (
    ALLOWED_EGRESS_MODES,
    MAX_EXEC_TIMEOUT_S,
    validate_exec_argv,
    validate_relative_sandbox_path,
)

logger = logging.getLogger(__name__)

MAX_COMMAND_CHARS = 2000  # the longest command (its argv, quoted as a shell would) a card shows in full
MAX_PATHS = 20  # the most paths one read names, each shown on its card
MAX_PATH_CHARS = 512
MAX_TEXT_CHARS = 255  # an image, a ref, a branch: the width of the session row's own columns
MAX_DRIVER_CHARS = 64
MAX_TASK_FILTER_CHARS = 128
MAX_LIST_LIMIT = 100
MAX_ID = 2**31 - 1  # an integer column's largest id
CREATE, LIST, SYNC = "sandbox_create", "sandbox_list", "sandbox_sync_repo"
EXEC, READ, DESTROY = "sandbox_exec", "sandbox_read_artifacts", "sandbox_destroy"
SESSION_ID = "session_id"
CURRENT_DIR = "."
GIT_REF = re.compile(r"[A-Za-z0-9._/-]+")  # the whole of a ref a key's sync names, nothing else
OPTION_MARK = "-"
PARENT_STEP = ".."
GIT_REF_WHAT = (f"a git ref of at most {MAX_TEXT_CHARS} letters, digits, '.', '_', '/' or '-', not starting "
                f"with '-' and without '..'")

NEEDS = "{action} needs {param}, so nothing was asked."
MUST_BE = "{param} of {action} must be {what}, so nothing was asked."
NO_SESSION = "There is no sandbox session with that session_id for this key, so nothing was asked."
NOT_ACTIVE = "That sandbox session is no longer active, so nothing was asked."
NO_REPOSITORY = ("That sandbox session has no repository and git connection bound, so there is nothing to sync "
                 "and nothing was asked.")
OFF_ITS_BRANCHES = "branch_name must start with the session's branch prefix {prefix}, so nothing was asked."
NO_CREDENTIAL = "There is no git connection with that credential_id in this workspace, so nothing was asked."
IMAGE_NOT_ALLOWED = "That image is not one this install's coding sandboxes may run, so nothing was asked."
COULD_NOT_CHECK = "This sandbox call could not be checked just now, so nothing was asked. Try again later."


class Param(NamedTuple):
    """One parameter of a sandbox action as a key's call must send it."""

    name: str
    required: bool
    check: Callable[[Any], bool]
    what: str


def _failed(error: str) -> Dict[str, Any]:
    return {"success": False, "error": error}


def _text(limit: int) -> Callable[[Any], bool]:
    return lambda value: isinstance(value, str) and 0 < len(value.strip()) <= limit


def _whole(low: int, high: int) -> Callable[[Any], bool]:
    return lambda value: isinstance(value, int) and not isinstance(value, bool) and low <= value <= high


def _flag(value: Any) -> bool:
    return isinstance(value, bool)


def _passes(validate: Callable[[Any], Any], value: Any) -> bool:
    """Whether ``validate`` (one of the sandbox's own validators) accepts ``value``."""
    try:
        validate(value)
    except (TypeError, ValueError, RuntimeError):
        return False
    return True


def _task_id(value: Any) -> bool:
    return isinstance(value, str) and _passes(validate_branch_prefix, value)


def _repo(value: Any) -> bool:
    return isinstance(value, str) and _passes(validate_repo_slug, value)


def _egress(value: Any) -> bool:
    return value in ALLOWED_EGRESS_MODES


def _session_id(value: Any) -> bool:
    return isinstance(value, str) and _passes(UUID, value)


def _argv(value: Any) -> bool:
    return (isinstance(value, list) and _passes(validate_exec_argv, value)
            and len(shlex.join(value)) <= MAX_COMMAND_CHARS)


def _git_ref(value: Any) -> bool:
    """A ref a key's sync names: git-ref characters only, no option, no step up the history."""
    return (isinstance(value, str) and 0 < len(value) <= MAX_TEXT_CHARS and GIT_REF.fullmatch(value) is not None
            and not value.startswith(OPTION_MARK) and PARENT_STEP not in value)


def _relative_path(value: Any) -> bool:
    return (isinstance(value, str) and len(value) <= MAX_PATH_CHARS
            and _passes(validate_relative_sandbox_path, value))


def _cwd(value: Any) -> bool:
    return value == CURRENT_DIR or _relative_path(value)


def _paths(value: Any) -> bool:
    return isinstance(value, list) and 0 < len(value) <= MAX_PATHS and all(_relative_path(p) for p in value)


_SESSION = Param(SESSION_ID, True, _session_id, "a sandbox session's id")
PARAMS: Mapping[str, Tuple[Param, ...]] = {
    CREATE: (
        Param("task_id", True, _task_id, "a ticket's number: 1 to 64 letters, digits, '.', '_' or '-'"),
        Param("image_ref", True, _text(MAX_TEXT_CHARS), f"a container image of at most {MAX_TEXT_CHARS} characters"),
        Param("repo", False, _repo, "an exact 'owner/name' repository"),
        Param("credential_id", False, _whole(1, MAX_ID), "a git connection's id"),
        Param("allow_write", False, _flag, "true or false"),
        Param("egress_mode", False, _egress, "proxy_only or mirror_allowlist"),
        Param("ttl_seconds", False, _whole(1, MAX_ID), "a whole number of seconds above 0"),
        Param("driver", False, _text(MAX_DRIVER_CHARS), "a sandbox driver's name"),
    ),
    LIST: (
        Param("task_id", False, _text(MAX_TASK_FILTER_CHARS),
              f"a task id of at most {MAX_TASK_FILTER_CHARS} characters"),
        Param("include_inactive", False, _flag, "true or false"),
        Param("limit", False, _whole(1, MAX_LIST_LIMIT), f"a whole number from 1 to {MAX_LIST_LIMIT}"),
    ),
    SYNC: (
        _SESSION,
        Param("base_ref", False, _git_ref, GIT_REF_WHAT),
        Param("branch_name", False, _git_ref, GIT_REF_WHAT),
        Param("depth", False, _whole(1, MAX_ID), "a whole number above 0"),
    ),
    EXEC: (
        _SESSION,
        Param("argv", True, _argv, f"a non-empty list of strings of at most {MAX_COMMAND_CHARS} characters in all"),
        Param("cwd", False, _cwd, "a relative folder inside the sandbox"),
        Param("timeout_s", False, _whole(1, MAX_EXEC_TIMEOUT_S),
              f"a whole number of seconds from 1 to {MAX_EXEC_TIMEOUT_S}"),
    ),
    READ: (
        _SESSION,
        Param("paths", True, _paths, f"a list of 1 to {MAX_PATHS} relative paths inside the sandbox"),
    ),
    DESTROY: (_SESSION,),
}


def params_refusal(action: str, params: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """The refusal of a call whose parameters are missing or malformed; None when each is as the action reads
    it. A parameter sent as null is one not sent."""
    for param in PARAMS.get(action, ()):
        value = params.get(param.name)
        if value is None:
            if param.required:
                return _failed(NEEDS.format(action=action, param=param.name))
            continue
        if not param.check(value):
            return _failed(MUST_BE.format(param=param.name, action=action, what=param.what))
    return None


def _edition_refusal() -> Optional[Dict[str, Any]]:
    from modules.tools.sandbox_tools import SANDBOXES_OFF

    caps = editions.current()
    if caps.allows_coding_sandboxes or getattr(caps, "allows_byo_sandboxes", False):
        return None
    return _failed(SANDBOXES_OFF)


def _keys_session(db: Any, workspace_id: Any, session_id: str) -> Optional[Any]:
    """The session ``session_id`` names in the key's workspace, when the key's create recorded it; else None."""
    from core.models.sandbox_sessions import SandboxSession
    from core.security.surface import server_key_principal

    principal = server_key_principal()
    if not principal:
        return None
    return (db.query(SandboxSession)
            .filter(SandboxSession.id == UUID(session_id), SandboxSession.workspace_id == UUID(str(workspace_id)),
                    SandboxSession.user_id == principal)
            .first())


def _as_utc(moment: datetime) -> datetime:
    return moment.replace(tzinfo=timezone.utc) if moment.tzinfo is None else moment


def _session_refusal(row: Any, action: str, params: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """Why the key's own session ``row`` cannot do what ``action`` asks; None when it can."""
    from core.models.sandbox_sessions import STATUS_ACTIVE, STATUS_DESTROYED, STATUS_EXPIRED

    if action == DESTROY:
        return _failed(NOT_ACTIVE) if row.status in (STATUS_DESTROYED, STATUS_EXPIRED) else None
    if row.status != STATUS_ACTIVE or _as_utc(row.expires_at) <= datetime.now(timezone.utc):
        return _failed(NOT_ACTIVE)
    if action != SYNC:
        return None
    if not row.repo or row.credential_id is None:
        return _failed(NO_REPOSITORY)
    branch = params.get("branch_name")
    if branch is not None and not str(branch).startswith(row.branch_prefix or ""):
        return _failed(OFF_ITS_BRANCHES.format(prefix=row.branch_prefix))
    return None


def _credential_refusal(db: Any, workspace_id: Any, credential_id: Any) -> Optional[Dict[str, Any]]:
    """A git connection a create names must be an active one of the key's workspace."""
    if credential_id is None:
        return None
    from core.models.credentials import Credential

    found = (db.query(Credential.id)
             .filter(Credential.id == int(credential_id), Credential.workspace_id == UUID(str(workspace_id)),
                     Credential.is_active.is_(True))
             .first())
    return None if found is not None else _failed(NO_CREDENTIAL)


def _workspace_has_byo_sessions(db: Any, ws_uuid: UUID) -> bool:
    from core.models.sandbox_sessions import STATUS_DESTROYED, STATUS_EXPIRED, SandboxSession
    from services.sandbox.byo_credentials import BYO_DRIVER_CREDENTIAL_TYPES

    return (
        db.query(SandboxSession.id)
        .filter(
            SandboxSession.workspace_id == ws_uuid,
            SandboxSession.driver.in_(tuple(BYO_DRIVER_CREDENTIAL_TYPES)),
            SandboxSession.status.notin_((STATUS_DESTROYED, STATUS_EXPIRED)),
        )
        .first()
        is not None
    )


def _byo_edition_world_refusal(db: Any, workspace_id: Any, action: str) -> Optional[Dict[str, Any]]:
    caps = editions.current()
    if caps.allows_coding_sandboxes:
        return None
    from modules.tools.sandbox_tools import SANDBOXES_OFF

    if not getattr(caps, "allows_byo_sandboxes", False) or db is None or workspace_id is None:
        return _failed(SANDBOXES_OFF)
    from services.sandbox.byo_credentials import list_configured_byo_drivers

    try:
        ws_uuid = workspace_id if isinstance(workspace_id, UUID) else UUID(str(workspace_id))
    except (TypeError, ValueError):
        return _failed(SANDBOXES_OFF)
    if list_configured_byo_drivers(db, ws_uuid):
        return None
    if action in (LIST, DESTROY) and _workspace_has_byo_sessions(db, ws_uuid):
        return None
    return _failed(SANDBOXES_OFF)


def world_refusal(db: Any, workspace_id: Any, action: str, params: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """The refusal of a well-formed call by what the key's workspace holds now; None when it may be asked."""
    byo_refusal = _byo_edition_world_refusal(db, workspace_id, action)
    if byo_refusal is not None:
        return byo_refusal
    if action == CREATE:
        from services.sandbox.manager import image_is_allowed

        if not image_is_allowed(params["image_ref"]):
            return _failed(IMAGE_NOT_ALLOWED)
        return _credential_refusal(db, workspace_id, params.get("credential_id"))
    if action not in (SYNC, EXEC, READ, DESTROY):
        return None
    row = _keys_session(db, workspace_id, params[SESSION_ID])
    if row is None:
        return _failed(NO_SESSION)
    return _session_refusal(row, action, params)


async def key_rule(db: Any, workspace_id: Any, action: str, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """On a server key's turn, the refusal of a coding sandbox call that may not be asked about (see the module's
    docstring); None when it may go on to wait for a person. Fails closed: an error refuses."""
    try:
        refusal = _edition_refusal() or params_refusal(action, params)
        if refusal is not None:
            return refusal
        return await run_in_threadpool(world_refusal, db, workspace_id, action, params)
    except Exception:  # noqa: BLE001 — logged; the call is refused plainly and nothing is asked
        logger.exception("[sandbox-key-rules] could not check %s in workspace %s", action, workspace_id)
        return _failed(COULD_NOT_CHECK)


__all__ = ["COULD_NOT_CHECK", "IMAGE_NOT_ALLOWED", "MAX_COMMAND_CHARS", "MAX_PATHS", "MUST_BE", "NEEDS",
           "NO_CREDENTIAL", "NO_REPOSITORY", "NO_SESSION", "NOT_ACTIVE", "OFF_ITS_BRANCHES", "PARAMS", "key_rule",
           "params_refusal", "world_refusal"]
