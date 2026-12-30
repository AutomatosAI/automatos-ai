"""PRD-320 US-102: save, read and archive workflows. A saved version is never changed.

Every function is limited to one workspace, and none commits: the caller commits the change with its audit row, or
neither. A save counts only from a person, which the routes check."""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any, Collection, Dict, List, Mapping, Optional, Sequence, Set, Tuple
from uuid import UUID

from sqlalchemy import and_
from sqlalchemy.orm import Session

from core.models.workflow_definitions import WorkflowDefinition, WorkflowVersion
from core.workspaces.audit import AuditService
from services.workflow_engine import confirm, people, repeat
from services.workflow_engine.checks import checks_here, checks_to_read
from services.workflow_engine.checks.composio_actions import validate_step_account_policy
from services.workflow_engine.format import BadWorkflow, Parsed, parse
from services.workflow_engine.format.reader import read
from services.workflow_engine.format.spec import Body, Catalogue
from services.workflow_engine.origin import Origin, refuse_if_kept_elsewhere

NEW, CHANGED, SAME, ONLY_HERE = "new", "changed", "same", "only here"


class NotFound(LookupError):
    """This workspace has no such workflow."""


class NameTaken(ValueError):
    """Another workflow of this workspace has the name."""


class OutOfDate(ValueError):
    """Someone saved a newer version meanwhile."""


@dataclass(frozen=True)
class FileResult:
    """What loading one file would do, or did."""

    path: str
    name: Optional[str]
    result: str
    version: Optional[int] = None
    error: Optional[str] = None
    line: Optional[int] = None
    # Once it is saved: the workflow, whether this version waits for a second person's yes, and the version that runs until then.
    id: Optional[UUID] = None
    waits: bool = False
    runs: Optional[int] = None


@dataclass(frozen=True)
class _Saver:
    """Who saves a version, who wrote it when that is not the same person, and where its file was read."""

    person: int
    writers: Sequence[int]
    note: Optional[str]
    came_from: Optional[Dict[str, Any]] = None


def definitions(db: Session, workspace_id: UUID, *, archived: bool = False) -> List[WorkflowDefinition]:
    query = db.query(WorkflowDefinition).filter(WorkflowDefinition.workspace_id == workspace_id)
    query = query.filter(WorkflowDefinition.archived_at.isnot(None) if archived else WorkflowDefinition.archived_at.is_(None))
    return query.order_by(WorkflowDefinition.title, WorkflowDefinition.name).all()


def definition(db: Session, workspace_id: UUID, definition_id: UUID, *, lock: bool = False) -> WorkflowDefinition:
    query = db.query(WorkflowDefinition).filter(
        WorkflowDefinition.id == definition_id, WorkflowDefinition.workspace_id == workspace_id)
    found = (query.with_for_update() if lock else query).first()
    if found is None:
        raise NotFound("There is no such workflow here.")
    return found


def version(db: Session, found: WorkflowDefinition, number: Optional[int] = None) -> WorkflowVersion:
    row = db.get(WorkflowVersion, (found.id, number or found.latest_version))
    if row is None:
        raise NotFound(f"{found.title} has no version {number}.")
    return row


def versions(db: Session, found: WorkflowDefinition) -> List[WorkflowVersion]:
    return db.query(WorkflowVersion).filter(WorkflowVersion.definition_id == found.id).order_by(
        WorkflowVersion.version.desc()).all()


def body_of(saved: WorkflowVersion) -> Body:
    """What a saved file says. It is read from the file each time, so there is nothing beside the file that could say something
    else. It was checked when it was saved and is not judged again: a rule that a later Automatos adds must not end a run that is
    under way, or close the record of one that is over. ``start`` does judge it again."""
    return body_in(saved.source)


@lru_cache(maxsize=256)
def body_in(source: str) -> Body:
    """What a file that was accepted says. Nobody may change it: it is shared."""
    return read(source)[0]


def name_is_free(db: Session, workspace_id: UUID, name: str) -> None:
    if _by_name(db, workspace_id, name) is not None:
        raise NameTaken(f"This workspace already has a workflow called {name}.")


def _check_composio_accounts(
    db: Session, workspace_id: UUID, body: Body, *, allow_blueprint_grant: bool = False,
) -> None:
    for step in repeat.iter_all_steps(body):
        if err := validate_step_account_policy(db, workspace_id, step, allow_blueprint_grant=allow_blueprint_grant):
            raise BadWorkflow(err, 1)


def create(
    db: Session, workspace_id: UUID, source: str, *, saved_by: int, note: Optional[str] = None, writers: Sequence[int] = (),
    allow_blueprint_grant: bool = False,
    **details: Any,
) -> WorkflowVersion:
    """Save a new workflow as its version 1. ``writers`` is who wrote it, when that is not who saves it. ``details`` go on the audit row."""
    refuse_if_kept_elsewhere(db, workspace_id)
    checks = checks_here(db, workspace_id)
    parsed = parse(source, checks)
    _check_composio_accounts(db, workspace_id, parsed.body, allow_blueprint_grant=allow_blueprint_grant)
    name_is_free(db, workspace_id, parsed.body["name"])
    return _first_version(db, workspace_id, parsed, checks, _Saver(saved_by, writers, note), **details)


def _first_version(
    db: Session, workspace_id: UUID, parsed: Parsed, checks: Catalogue, by: _Saver, *, module_id: Optional[str] = None, **details: Any,
) -> WorkflowVersion:
    found = WorkflowDefinition(workspace_id=workspace_id, name=parsed.body["name"], title=parsed.body["title"], latest_version=0, module_id=module_id)
    db.add(found)
    db.flush()
    return _add_version(db, found, parsed, checks, by, **details)


def save(
    db: Session, workspace_id: UUID, definition_id: UUID, source: str, *, saved_by: int, based_on: int,
    note: Optional[str] = None, writers: Sequence[int] = (), **details: Any,
) -> WorkflowVersion:
    """Save the next version. ``based_on`` is the version the change was made to: if a newer one is there, ``OutOfDate``."""
    checks = checks_here(db, workspace_id)
    parsed = parse(source, checks)
    _check_composio_accounts(db, workspace_id, parsed.body)
    found = definition(db, workspace_id, definition_id, lock=True)
    refuse_if_kept_elsewhere(db, workspace_id, found)
    if parsed.body["name"] != found.name:
        raise BadWorkflow(f"this workflow is called {found.name}. A file with another name is another workflow", 1)
    if based_on != found.latest_version:
        raise OutOfDate(f"Version {found.latest_version} was saved after you opened version {based_on}.")
    latest = version(db, found)
    if latest.digest == parsed.digest:
        return latest
    return _add_version(db, found, parsed, checks, _Saver(saved_by, writers, note), **details)


def may_run(db: Session, found: WorkflowDefinition, checks: Optional[Catalogue] = None) -> Optional[WorkflowVersion]:
    """The latest version that may run. A newer one may still wait for a second person's yes (``confirm``)."""
    checks = checks or checks_to_read(db, found.workspace_id)
    return next((one for one in versions(db, found) if not confirm.waits(one, body_of(one), checks)), None)


def wrote(db: Session, found: WorkflowDefinition, saved: WorkflowVersion, checks: Catalogue) -> List[int]:
    """Everyone who wrote any of what is new in this version since the last one that may run. A version that nobody said yes to is still
    in the ones after it, so whoever wrote it cannot say yes to those alone."""
    who = set(confirm.writers_of(saved))
    for one in versions(db, found):
        if one.version < saved.version:
            if not confirm.waits(one, body_of(one), checks):
                break
            who |= set(confirm.writers_of(one))
    return sorted(who)


def waiting(db: Session, workspace_id: UUID, found: Collection[WorkflowDefinition]) -> Set[UUID]:
    """Those of these workflows whose latest version may not run yet."""
    latest = db.query(WorkflowVersion).join(WorkflowDefinition, and_(
        WorkflowDefinition.id == WorkflowVersion.definition_id, WorkflowDefinition.latest_version == WorkflowVersion.version)).filter(
        WorkflowDefinition.id.in_([one.id for one in found]), WorkflowVersion.confirmed_at.is_(None)).all()
    checks = checks_to_read(db, workspace_id) if latest else {}
    return {one.definition_id for one in latest if confirm.waits(one, body_of(one), checks)}


def let_run(db: Session, workspace_id: UUID, definition_id: UUID, number: int, person: int) -> WorkflowVersion:
    """A second person says that this version may run (US-307)."""
    found = definition(db, workspace_id, definition_id, lock=True)
    saved = version(db, found, number)
    checks = checks_to_read(db, workspace_id)
    if saved.confirmed_at is not None:
        raise confirm.CannotConfirm(f"{people.name_of(db, saved.confirmed_by)} already said that version {number} may run.")
    if not confirm.waits(saved, body_of(saved), checks):
        raise confirm.CannotConfirm(f"Version {number} changes nothing outside, so it may run without this.")
    members, who = people.members_of(db, workspace_id), wrote(db, found, saved, checks)
    if (why := confirm.why_not(members, saved, who, person)) is not None:
        raise confirm.CannotConfirm(f"{why}.")
    confirm.say_yes(saved, who, members, person, datetime.now(timezone.utc))
    AuditService(db).add(workspace_id, person, "workflow:version_confirmed", **_resource(found), details=dict(confirm.record(saved, who, person, members)))
    db.flush()
    return saved


def set_archived(db: Session, workspace_id: UUID, definition_id: UUID, archived: bool, *, by: int) -> WorkflowDefinition:
    """An archived workflow starts no run. Its versions and runs stay."""
    found = definition(db, workspace_id, definition_id, lock=True)
    if bool(found.archived_at) == archived:
        return found
    found.archived_at = datetime.now(timezone.utc) if archived else None
    db.flush()
    if archived:
        from services.workflow_engine.by_itself import turn_off_with  # it reads this module

        turn_off_with(db, found, by=by)
        AuditService(db).add(workspace_id, by, "workflow:archived", **_resource(found))
    else:
        AuditService(db).add(workspace_id, by, "workflow:restored", **_resource(found))
    return found


def load(
    db: Session, workspace_id: UUID, files: Sequence[Tuple[str, str]], *, saved_by: int, dry_run: bool, origin: Optional[Origin] = None,
) -> Tuple[bool, List[FileResult]]:
    """Make the saved workflows match ``files``: ``(whether every file is good, what happens to each)``. ``origin``: the module or the
    repository that keeps them, or nothing when a person gives them by hand.

    One bad file, and nothing is saved. A workflow with no file is named and left alone, never archived."""
    if origin is None:
        refuse_if_kept_elsewhere(db, workspace_id)
    checks, owner = checks_here(db, workspace_id), origin.module_id if origin else None
    good, results = _read_all(files, checks)
    here = {one.name: one for one in db.query(WorkflowDefinition).filter(
        WorkflowDefinition.workspace_id == workspace_id).order_by(WorkflowDefinition.id).with_for_update()}
    taken = {path: _of_another(here[one.body["name"]], owner) for path, one in good if one.body["name"] in here}
    results = [replace(one, result="refused", error=taken[one.path], line=1) if taken.get(one.path) else one for one in results]
    if any(one.error for one in results):
        return False, results
    load_one = _Load(db, workspace_id, checks, saved_by, dry_run, origin)
    done = [load_one(path, one, here.get(one.body["name"])) for path, one in good]
    left = [FileResult("", name, ONLY_HERE, found.latest_version) for name, found in sorted(here.items())
            if found.archived_at is None and found.module_id == owner and name not in {one.body["name"] for _, one in good}]
    return True, done + left


def _of_another(found: WorkflowDefinition, owner: Optional[str]) -> Optional[str]:
    """Why these files may not change a workflow that is here already."""
    if found.module_id == owner:
        return None
    return f"{found.name} is the name of a workflow here that " + (f"the module {found.module_id} brought" if found.module_id else "no module brought")


def _read_all(files: Sequence[Tuple[str, str]], checks: Catalogue) -> Tuple[List[Tuple[str, Parsed]], List[FileResult]]:
    good: List[Tuple[str, Parsed]] = []
    results: List[FileResult] = []
    taken: Dict[str, str] = {}
    for path, source in files:
        try:
            one = parse(source, checks)
        except BadWorkflow as problem:
            results.append(FileResult(path, None, "refused", error=problem.message, line=problem.line))
            continue
        name = one.body["name"]
        if name in taken:
            results.append(FileResult(path, name, "refused", error=f"{taken[name]} is also called {name}", line=1))
            continue
        taken[name] = path
        good.append((path, one))
        results.append(FileResult(path, name, "read"))
    return good, results


@dataclass(frozen=True)
class _Load:
    """Loads one file after another, all in the same way."""

    db: Session
    workspace_id: UUID
    checks: Catalogue
    saved_by: int
    dry_run: bool
    origin: Optional[Origin]

    def __call__(self, path: str, parsed: Parsed, found: Optional[WorkflowDefinition]) -> FileResult:
        name = parsed.body["name"]
        if found is None:
            return FileResult(path, name, NEW, 1) if self.dry_run else self._saved(path, NEW, parsed, self._new(path, parsed))
        if version(self.db, found).digest == parsed.digest:
            return FileResult(path, name, SAME, found.latest_version)
        if self.dry_run:
            return FileResult(path, name, CHANGED, found.latest_version + 1)
        return self._saved(path, CHANGED, parsed, _add_version(self.db, found, parsed, self.checks, self._by(path)))

    def _saved(self, path: str, result: str, parsed: Parsed, row: WorkflowVersion) -> FileResult:
        runs = may_run(self.db, self.db.get(WorkflowDefinition, row.definition_id))
        return FileResult(path, parsed.body["name"], result, row.version, id=row.definition_id, waits=confirm.waits(row, parsed.body, self.checks),
                          runs=runs.version if runs else None)

    def _new(self, path: str, parsed: Parsed) -> WorkflowVersion:
        owner = self.origin.module_id if self.origin else None
        return _first_version(self.db, self.workspace_id, parsed, self.checks, self._by(path), module_id=owner)

    def _by(self, path: str) -> _Saver:
        return _Saver(self.saved_by, (), self.origin.note if self.origin else f"Loaded from {path}", self.origin.of(path) if self.origin else None)


def _by_name(db: Session, workspace_id: UUID, name: str) -> Optional[WorkflowDefinition]:
    return db.query(WorkflowDefinition).filter(
        WorkflowDefinition.workspace_id == workspace_id, WorkflowDefinition.name == name).first()


def _add_version(
    db: Session, found: WorkflowDefinition, parsed: Parsed, checks: Catalogue, by: _Saver, **details: Any,
) -> WorkflowVersion:
    then = checks_to_read(db, found.workspace_id)  # what is saved already may use a check that is gone, and this may be its repair
    runs = may_run(db, found, then)
    found.latest_version += 1
    found.title = parsed.body["title"]
    row = WorkflowVersion(definition_id=found.id, version=found.latest_version, source=parsed.text,
                          digest=parsed.digest, note=by.note, saved_by=by.person, writers=sorted(by.writers) or [by.person], yeses=[], came_from=by.came_from,
                          follows_changes=runs is not None and confirm.changes_outside(body_of(runs), then))
    db.add(row)
    AuditService(db).add(found.workspace_id, by.person, "workflow:saved", **_resource(found),
                         details={"version": row.version, "digest": row.digest, **({"came_from": by.came_from} if by.came_from else {}), **details})
    db.flush()
    if confirm.waits(row, parsed.body, checks):
        confirm.ask(db, found, row, wrote(db, found, row, then))
    return row


def _resource(found: WorkflowDefinition) -> Mapping[str, Any]:
    return {"resource_type": "workflow", "resource_id": found.id, "resource_name": found.title}
