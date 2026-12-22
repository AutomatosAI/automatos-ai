"""A workspace's own version of a module's described page (PRD-288 §11.6, D41, D42), in A2UI (PRD-300 §5.12).

Every document this file answers is one A2UI 1.0 ``createSurface`` message on core's catalogue, its surface id
``page_format.module_surface_id``; ``catalogue`` in each answer is that catalogue's id. A stored version still in
the old format (``automatos-page/v1``: a row the migration left, or one restored from a backup) is converted when it
is read (``page_format.as_a2ui``); a save in the old format is refused (``OLD_FORMAT_WRITE``), so every row written
from now on is A2UI.

The document a module ships is the page's default (``page_defaults.default_pages_for``). A workspace manager
may save the workspace's own version (``save_page_version``), go back to the default (``page_back_to_default``),
and compare the two (``compare_page``). Where the edition says page changes need approval
(``editions.current().page_changes_need_approval``, the enterprise edition), a saved version waits until
another manager approves it (``decide_page_version``), and until then everyone sees what was shown before.

Each function takes a ``PageCaller``, so a route and Auto's tool call the same checks, and raises
``PageProblem`` with the status and a sentence: 404 for a module, a page, a version or an answer that is not
there for this caller, 403 for a caller who may not, 409 while the module's state or the page's lock forbids a
change, 422 for a document or a note that does not fit. Nothing here commits: the caller commits once, and each
change adds its one audit row (``packages.audit_row``: the module's id, the page's id, what was done, never the
document) to the same transaction.

* **Read** (``read_page``): a caller who may use the module (present, allowed and on, and their role holds one of
  its keys: ``visible.is_visible``). The workspace's ``shown`` row is served when there is one, it still passes
  ``checked_module_page`` against the installed module, and the page is not locked; otherwise the default. A row
  that no longer fits is kept, and ``stale`` says why. Only a manager is told about a version that waits.
* **Locked** (``locked_by`` on the DEFAULT document and the module's types): no workspace version is shown or
  saved. A workspace's document cannot say ``locked`` (its ``app_automatos_page`` extension): only the module
  decides. Nor may a workspace's version
  show a record type marked ``evidence`` unless the module's default says ``"locked": false`` (409): otherwise a
  version would put the module's evidence on a page the module did not unlock.
* **Back to the default** needs the module on and not read-only, as a save does, but not an unlocked page: a
  page that became locked can always go back to the module's own.
* **A default that no longer reads** (a stored package's page document that a later core refuses) is 404 with a
  sentence for every page of the module, and the refusal is logged.
* **A version is a page document and nothing else**, checked as §11.4 and PRD-300 §5.3 say, so a body that tries to
  carry a record type, a permission key or an action is refused as a document with a key the format does not have.
"""
from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, Mapping, Optional, Tuple

from sqlalchemy.orm import Session

from core import editions
from core.models.module_host import (
    PAGE_REFUSED, PAGE_REPLACED, PAGE_SHOWN, PAGE_WAITING, PAGE_WITHDRAWN, PageDocument,
)
from modules.policy.roles import workspace_has_permission
from services.a2ui_pages.catalogue import CATALOG_ID, DOCUMENT_MAX_BYTES, MODULE_PAGE
from services.a2ui_pages.compare import changes_between
from services.a2ui_pages.document import CheckedPage, PageRefused, locked_of
from services.module_host.errors import ManifestRefused, shown as quoted
from services.module_host.ids import is_module_id, page_href
from services.module_host.packages import Actor, audit_row, package_of
from services.module_host.page_defaults import DefaultPage, default_pages_for
from services.module_host.page_format import (
    AS_STORED, OLD_FORMAT_WRITE, as_a2ui, checked_module_page, is_page_v1, module_surface_id, served,
)
from services.module_host.page_meaning import evidence_types_named, locked_by
from services.module_host.records.declared import Declared, declared_for
from services.module_host.states import NOT_ALLOWED, NOT_PRESENT, ON, READ_ONLY, ModuleState, state_of
from services.module_host.visible import is_visible, shown_pages
from services.page_documents import store

logger = logging.getLogger(__name__)

NOT_FOUND, FORBIDDEN, CONFLICT, UNFIT = 404, 403, 409, 422
MANAGE_PERMISSION = "workspace:manage"
NOTE_MAX = 500
DOCUMENT_WHERE = "the document"
SOURCE_DEFAULT, SOURCE_WORKSPACE = "default", "workspace"
AGAINST_DEFAULT, AGAINST_WAITING = "default", "waiting"
NAME_WAITING = "waiting"

PAGE_SAVED = "module:page_version_saved"
PAGE_WAITS = "module:page_version_waiting"
PAGE_TO_DEFAULT = "module:page_back_to_default"
PAGE_APPROVED = "module:page_version_approved"
PAGE_REFUSED_ACTION = "module:page_version_refused"

UNKNOWN_MODULE = "This install does not know that module."
NOT_USABLE = "The module {module} is not on in this workspace, or you may not use it."
NO_PAGE = "The module {module} has no page {page}."
NOT_A_MANAGER = "Only a workspace owner or admin can change a module's page."
NOT_WRITABLE = "The pages of {module} can't be changed now. {reason}"
LOCKED = "The module {module} locks the page {page}, so this workspace can't keep its own version of it."
LOCK_IN_VERSION = ("A workspace's version of a page can't say whether the page is locked: only the module's own "
                   "page can. Take out the extension app_automatos_page.")
NOTE_TOO_LONG = "The note is {length} characters long; a note is at most 500 characters."
NO_VERSION = "This workspace has no version of its own of this page."
NOTHING_WAITS = "No version of this page waits for approval."
NOT_THE_WAITING = "That version of the page is not the one that waits for approval."
NO_APPROVAL = "Page changes do not need approval on this install."
OWN_VERSION = "You saved this version, so another workspace owner or admin must approve or refuse it."
NO_PERSON = "Approving a page's version needs a person who is signed in."
NO_PERSON_CHANGES = ("Page changes need approval on this install, so a page is changed by a person who is "
                     "signed in.")
NO_KNOWN_AUTHOR = ("Nobody is recorded as the person who saved this version, so it can't be approved. Refuse it, "
                   "then save the change again.")
UNKNOWN_AGAINST = "Compare the page against 'default' or 'waiting'."
RACED = "Someone changed this page at the same moment. Look at the page again, then save your change again."
EVIDENCE_IN_VERSION = ("This version shows the record type {type}, which the module {module} marks as evidence: a "
                       "module's evidence can be shown only on a page the module unlocked.")
PAGES_UNREADABLE = "The pages of the module {module} can't be read on this install."


@dataclass(frozen=True)
class PageCaller:
    """Who asks: their workspace, their ``users.id`` (or None) and their workspace role (or None)."""

    workspace_id: Any
    user_id: Optional[int]
    role: Optional[str]  # "owner" | "admin" | "editor" | "viewer" | None


class PageProblem(Exception):
    """What a page function refuses: ``status`` (404, 403, 409 or 422) and ``message``, a sentence for a person."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


@dataclass(frozen=True)
class _Page:
    """A described page of a module, as one workspace has it installed."""

    state: ModuleState
    declared: Declared
    default: DefaultPage
    default_digest: str  # the sha256 of the default page's file as the package ships it (``DefaultPage.digest``)
    page_ids: FrozenSet[str]
    locked: bool
    key: store.PageKey
    surface_id: str  # ``module_surface_id`` of the module and the page


@dataclass(frozen=True)
class _Shown:
    """What a page shows now: the document, where it came from, the workspace's row behind it, and why a
    workspace's row is not shown (``stale``)."""

    document: Dict[str, Any]
    source: str
    row: Optional[PageDocument]
    stale: Optional[str]


# --------------------------------------------------------------------------- the five functions


def read_page(db: Session, caller: PageCaller, module_id: str, page_id: str) -> Dict[str, Any]:
    """The page as this caller sees it (§11.6's GET answer); 404 when the module is unknown here, the caller may
    not use it, or it has no described page ``page_id``."""
    state = _module_state(db, caller, module_id)
    if not is_visible(state, caller.role):
        raise PageProblem(NOT_FOUND, NOT_USABLE.format(module=module_id))
    return _answer(db, caller, _page_in(state, caller, page_id))


def save_page_version(db: Session, caller: PageCaller, module_id: str, page_id: str, document: Any,
                      note: Optional[str]) -> Dict[str, Any]:
    """Save the workspace's own version of the page: shown at once, or waiting where changes need approval
    (an older waiting version is withdrawn; there the save needs a person, its author). Answers the page as
    ``read_page`` does."""
    page = _managed_page(db, caller, module_id, page_id)
    _check_author_known(caller)
    _check_changeable(page)
    checked = _checked_version(page, document, note)
    _check_no_evidence(page, checked)
    waits = _needs_approval()
    status = PAGE_WAITING if waits else PAGE_SHOWN
    try:
        rows = store.locked_live_rows(db, page.key)
        earlier = rows.waiting if waits else rows.shown
        if earlier is not None:
            store.retire(db, earlier, PAGE_WITHDRAWN if waits else PAGE_REPLACED, decided_by=caller.user_id)
        row = store.add_row(db, page.key, document=checked, default_digest=page.default_digest, status=status,
                            note=note or None, created_by=caller.user_id)
    except store.PageRaced:
        raise PageProblem(CONFLICT, RACED) from None
    _audit(db, caller, page, PAGE_WAITS if waits else PAGE_SAVED, (row,))
    return _answer(db, caller, page)


def page_back_to_default(db: Session, caller: PageCaller, module_id: str, page_id: str) -> Dict[str, Any]:
    """Back to the module's default, in one action: the shown version and any waiting one are withdrawn, and
    nothing is deleted. A manager only (a person, where changes need approval), while the module is on and not
    read-only (a locked page may go back). Answers the page as ``read_page`` does."""
    page = _managed_page(db, caller, module_id, page_id)
    _check_author_known(caller)
    _check_state(page)
    rows = store.locked_live_rows(db, page.key)
    withdrawn = [store.retire(db, row, PAGE_WITHDRAWN, decided_by=caller.user_id)
                 for row in (rows.shown, rows.waiting) if row is not None]
    if withdrawn:
        _audit(db, caller, page, PAGE_TO_DEFAULT, tuple(withdrawn))
    return _answer(db, caller, page)


def compare_page(db: Session, caller: PageCaller, module_id: str, page_id: str, against: str) -> Dict[str, Any]:
    """``{left, right, changes}``: the default beside the workspace's version (``against="default"``), or what is
    shown now beside the version that waits (``against="waiting"``). A manager only."""
    page = _managed_page(db, caller, module_id, page_id)
    rows = store.live_rows(db, page.key)
    if against == AGAINST_DEFAULT:
        if rows.shown is None:
            raise PageProblem(NOT_FOUND, NO_VERSION)
        left = (SOURCE_DEFAULT, _plain(page.default.document))
        right = (SOURCE_WORKSPACE, served(rows.shown.document, page.surface_id))
    elif against == AGAINST_WAITING:
        if rows.waiting is None:
            raise PageProblem(NOT_FOUND, NOTHING_WAITS)
        shown = _shown_of(rows.shown, page)
        left, right = (shown.source, shown.document), (NAME_WAITING, served(rows.waiting.document, page.surface_id))
    else:
        raise PageProblem(UNFIT, UNKNOWN_AGAINST)
    return {"left": {"name": left[0], "document": left[1]}, "right": {"name": right[0], "document": right[1]},
            "changes": changes_between(left[1], right[1], MODULE_PAGE)}


def decide_page_version(db: Session, caller: PageCaller, module_id: str, page_id: str, version_id: Any,
                        approve: bool) -> Dict[str, Any]:
    """Approve or refuse the version that waits, where changes need approval (404 elsewhere). Approved, by another
    manager than the person who saved it, it is shown and the one shown before is replaced; refused, by any
    manager (its author withdrawing it too), it is dropped. A version with no recorded author is refused or
    saved again, never approved: nobody can be shown to be another person than its author. Answers the page
    as ``read_page`` does."""
    if not _needs_approval():
        raise PageProblem(NOT_FOUND, NO_APPROVAL)
    page = _managed_page(db, caller, module_id, page_id)
    if approve:
        _check_changeable(page)
    rows = store.locked_live_rows(db, page.key)
    waiting = rows.waiting
    if waiting is None or waiting.id != _version_uuid(version_id):
        raise PageProblem(NOT_FOUND, NOT_THE_WAITING)
    if caller.user_id is None:
        raise PageProblem(FORBIDDEN, NO_PERSON)
    if approve and waiting.created_by is None:
        raise PageProblem(CONFLICT, NO_KNOWN_AUTHOR)
    if approve and waiting.created_by == caller.user_id:
        raise PageProblem(FORBIDDEN, OWN_VERSION)
    if approve:
        _approve(db, caller, page, rows)
    else:
        store.retire(db, waiting, PAGE_REFUSED, decided_by=caller.user_id)
    _audit(db, caller, page, PAGE_APPROVED if approve else PAGE_REFUSED_ACTION, (waiting,))
    return _answer(db, caller, page)


# --------------------------------------------------------------------------- finding the page


def _module_state(db: Session, caller: PageCaller, module_id: str) -> ModuleState:
    """The module's state for the caller's workspace; 404 when the install holds no readable package for it."""
    package = package_of(db, module_id) if is_module_id(module_id) else None
    state = state_of(db, caller.workspace_id, package) if package is not None else None
    if state is None:
        raise PageProblem(NOT_FOUND, UNKNOWN_MODULE)
    return state


def _page_in(state: ModuleState, caller: PageCaller, page_id: str) -> _Page:
    """The described page ``page_id`` of the module, of a part that is not left out; 404 otherwise."""
    shown_ids = {page.id for page in shown_pages(state)}
    default = _defaults_of(state).get(page_id) if page_id in shown_ids else None
    if default is None:
        raise PageProblem(NOT_FOUND, NO_PAGE.format(module=state.module_id, page=page_id))
    declared = declared_for(state.package)
    page_ids = frozenset(page.id for part in state.manifest.parts for page in part.pages)
    key = store.PageKey(workspace_id=caller.workspace_id, owner_id=state.module_id, page_id=page_id)
    return _Page(state=state, declared=declared, default=default, default_digest=default.digest, page_ids=page_ids,
                 locked=locked_by(default.document, declared), key=key,
                 surface_id=module_surface_id(state.module_id, page_id))


def _defaults_of(state: ModuleState) -> Mapping[str, DefaultPage]:
    """The module's default pages; 404 with a sentence (the refusal logged) when its stored page documents no longer
    read on this core."""
    try:
        return default_pages_for(state.package)
    except ManifestRefused as refused:
        logger.warning("[module_pages] the pages of module %s can't be read: %s", state.module_id, refused)
        raise PageProblem(NOT_FOUND, PAGES_UNREADABLE.format(module=state.module_id)) from None


def _managed_page(db: Session, caller: PageCaller, module_id: str, page_id: str) -> _Page:
    """The page, for a workspace manager: 404 for an unknown module or page, 403 for anyone else."""
    state = _module_state(db, caller, module_id)
    if not _manages(caller):
        raise PageProblem(FORBIDDEN, NOT_A_MANAGER)
    return _page_in(state, caller, page_id)


def _manages(caller: PageCaller) -> bool:
    """Whether the caller is a workspace manager (owner or admin: ``workspace:manage``)."""
    return workspace_has_permission(caller.role, MANAGE_PERMISSION)


def _check_author_known(caller: PageCaller) -> None:
    """Where page changes need approval, 403 for a caller with no person: the approval rule (another manager
    than the author) can be judged only when the version's author is a known person. Elsewhere a change with
    no person is kept as before, with no author (the local edition's operator may have no ``users`` row)."""
    if _needs_approval() and caller.user_id is None:
        raise PageProblem(FORBIDDEN, NO_PERSON_CHANGES)


def _needs_approval() -> bool:
    """Whether a saved version waits for another manager here (the edition's capability, D42)."""
    return editions.current().page_changes_need_approval


# --------------------------------------------------------------------------- the checks of a change


def _check_state(page: _Page) -> None:
    """409, with the state's reason, unless the module is on and not read-only here."""
    state = page.state
    if state.state != ON:
        reasons = {NOT_ALLOWED: state.allowed.reason, NOT_PRESENT: state.present.reason,
                   READ_ONLY: state.read_only_reason}
        reason = reasons.get(state.state, state.on.reason) or ""
        raise PageProblem(CONFLICT, NOT_WRITABLE.format(module=state.module_id, reason=reason).strip())


def _check_changeable(page: _Page) -> None:
    """409 unless the module is on and not read-only here and the page is not locked."""
    _check_state(page)
    if page.locked:
        raise PageProblem(CONFLICT, LOCKED.format(module=page.state.module_id, page=page.key.page_id))


def _check_no_evidence(page: _Page, checked: Mapping[str, Any]) -> None:
    """409 when the version (which has no ``locked`` key) shows a record type marked evidence and the module's
    default does not say ``"locked": false``: only the module unlocks its evidence (§11.6)."""
    if locked_of(page.default.document) is False or not locked_by(checked, page.declared):
        return
    named = evidence_types_named(checked, page.declared)[0]
    raise PageProblem(CONFLICT, EVIDENCE_IN_VERSION.format(type=quoted(named), module=page.state.module_id))


def _checked_version(page: _Page, document: Any, note: Optional[str]) -> Dict[str, Any]:
    """``document`` as an A2UI page that fits the installed module, its surface id core's, or 422 with the sentence:
    a note longer than ``NOTE_MAX``, a document in the old format, anything ``checked_module_page`` refuses, or a
    ``locked`` (the ``app_automatos_page`` extension)."""
    if note is not None and len(note) > NOTE_MAX:
        raise PageProblem(UNFIT, NOTE_TOO_LONG.format(length=len(note)))
    if is_page_v1(document):
        raise PageProblem(UNFIT, OLD_FORMAT_WRITE)
    checked = _checked(page, document, DOCUMENT_MAX_BYTES)
    if checked.locked is not None:
        raise PageProblem(UNFIT, LOCK_IN_VERSION)
    return _plain(checked.document)


def _checked(page: _Page, document: Any, max_bytes: Optional[int]) -> CheckedPage:
    """``checked_module_page`` of ``document`` (read as A2UI) against the installed module, its size cap
    ``max_bytes`` (64 KiB for a save, ``AS_STORED`` for a stored version read or approved); 422 with its sentence."""
    try:
        return checked_module_page(as_a2ui(document, page.surface_id), page.declared, page.page_ids,
                                   surface_id=page.surface_id, where=DOCUMENT_WHERE, max_bytes=max_bytes)
    except PageRefused as refused:
        raise PageProblem(UNFIT, refused.message) from None


def _approve(db: Session, caller: PageCaller, page: _Page, rows: store.LiveRows) -> None:
    """Show the waiting version, still checked against the installed module (422) and its evidence rule (409),
    and replace the shown one."""
    _check_no_evidence(page, _checked(page, rows.waiting.document, AS_STORED).document)
    try:
        if rows.shown is not None:
            store.retire(db, rows.shown, PAGE_REPLACED, decided_by=caller.user_id)
        store.promote(db, page.key, rows.waiting, decided_by=caller.user_id)
    except store.PageRaced:
        raise PageProblem(CONFLICT, RACED) from None


def _version_uuid(version_id: Any) -> Optional[uuid.UUID]:
    """``version_id`` as a row id; None for a text that is not one (no row has it)."""
    if isinstance(version_id, uuid.UUID):
        return version_id
    try:
        return uuid.UUID(str(version_id))
    except ValueError:
        return None


def _audit(db: Session, caller: PageCaller, page: _Page, action: str, rows: Tuple[PageDocument, ...]) -> None:
    """One audit row for a change of the page, in the change's transaction: the page, the versions it touched and
    their status after it, never a document."""
    details = {"page": page.key.page_id, "versions": [{"version": str(row.id), "status": row.status} for row in rows]}
    db.add(audit_row(Actor(workspace_id=caller.workspace_id, user_id=caller.user_id), action,
                     page.state.module_id, details))


# --------------------------------------------------------------------------- the answer


def _shown_of(row: Optional[PageDocument], page: _Page) -> _Shown:
    """What the page shows: the workspace's ``row`` when there is one, it still fits the installed module (its
    types and fields, and its evidence rule) and the page is not locked; else the default, with ``stale`` saying
    why a row that no longer fits is not shown."""
    default = _plain(page.default.document)
    if row is None or page.locked:
        return _Shown(document=default, source=SOURCE_DEFAULT, row=None, stale=None)
    try:
        document = _checked(page, row.document, AS_STORED).document
        _check_no_evidence(page, document)
    except PageProblem as problem:  # it no longer fits, or shows evidence the module no longer unlocks
        return _Shown(document=default, source=SOURCE_DEFAULT, row=None, stale=problem.message)
    return _Shown(document=_plain(document), source=SOURCE_WORKSPACE, row=row, stale=None)


def _answer(db: Session, caller: PageCaller, page: _Page) -> Dict[str, Any]:
    """§11.6's answer for the page, as this caller sees it now."""
    rows = store.live_rows(db, page.key)
    shown = _shown_of(rows.shown, page)
    manager = _manages(caller)
    listed = page.default.page
    module_id = page.state.module_id
    return {
        "module": module_id,
        "page": {"id": listed.id, "path": listed.path, "label": listed.label,
                 "href": page_href(module_id, listed.path)},
        "document": shown.document,
        "source": shown.source,
        "locked": page.locked,
        "can_change": manager and page.state.state == ON and not page.locked,
        "needs_approval": _needs_approval(),
        "default_digest": page.default_digest,
        "newer_default": shown.row is not None and shown.row.default_digest != page.default_digest,
        "stale": shown.stale,
        "waiting": _waiting_view(rows.waiting, caller) if manager else None,
        "catalogue": CATALOG_ID,
    }


def _waiting_view(row: Optional[PageDocument], caller: PageCaller) -> Optional[Dict[str, Any]]:
    """``{version, by_you, created_at, note}`` for the version that waits, or None."""
    if row is None:
        return None
    return {"version": str(row.id), "by_you": caller.user_id is not None and row.created_by == caller.user_id,
            "created_at": row.created_at.isoformat() if row.created_at else None, "note": row.note}


def _plain(value: Any) -> Any:
    """``value`` as plain JSON data: every mapping a dict and every sequence a list, so it can be stored and served."""
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


__all__ = [
    "PAGE_APPROVED", "PAGE_REFUSED_ACTION", "PAGE_SAVED", "PAGE_TO_DEFAULT", "PAGE_WAITS", "PageCaller",
    "PageProblem", "compare_page", "decide_page_version", "page_back_to_default", "read_page", "save_page_version",
]
