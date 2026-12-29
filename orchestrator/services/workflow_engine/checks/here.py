"""The checks of one workspace: those that every workspace has, and those that its own API packs offer (US-303).

``checks_here`` is for a file that is being judged: a check it does not have is a mistake in the file. ``checks_to_read`` is for
a file that was accepted before. A pack can be taken away since, and what was saved still opens: the check says that it is gone,
and counts as one that changes something."""
from __future__ import annotations

from typing import Any, Dict, Iterator, Mapping, Optional
from uuid import UUID

from sqlalchemy.orm import Session

from services.workflow_engine.checks.base import Call, CannotTell, Check, CheckFailed, Ticket
from services.workflow_engine.checks.catalogue import CATALOGUE
from services.workflow_engine.checks.composio_actions import is_composio_check_name, resolve_composio_check
from services.workflow_engine.checks.packs import offered
from services.workflow_engine.format import kinds
from services.workflow_engine.format.spec import CheckSpec

GONE = "The check {name} is not here any more. The API pack that offers it was changed, turned off or taken away"


class _Anything(Dict[str, Any]):
    """The parts of an answer that nobody can name any more. Each is text."""

    def __contains__(self, name: object) -> bool:
        return True

    def __missing__(self, name: str) -> str:
        return kinds.TEXT


def gone(name: str) -> Check:
    async def fail(_call: Call) -> Mapping[str, Any]:
        raise CheckFailed(GONE.format(name=name))

    async def cannot_tell(_call: Call) -> Optional[Mapping[str, Any]]:
        raise CannotTell(GONE.format(name=name))

    async def no_ticket(_call: Call) -> Ticket:
        raise CheckFailed(GONE.format(name=name))

    return Check(CheckSpec(takes={}, gives=_Anything(), changes=True), f"{name}, which is gone", f"Use {name}, which is not here any more",
                 fail, cannot_tell, permission="workspace:manage", gone=True, ticket=no_ticket)


class _Here(Mapping[str, Check]):
    """The packs are read once, and only when something asks for a check that is not one of ours."""

    def __init__(self, db: Session, workspace_id: UUID, *, to_read: bool) -> None:
        self._db, self._workspace_id, self._to_read = db, workspace_id, to_read
        self._from_packs: Optional[Mapping[str, Check]] = None

    def _packs(self) -> Mapping[str, Check]:
        if self._from_packs is None:
            self._from_packs = offered(self._db, self._workspace_id)
        return self._from_packs

    def __getitem__(self, name: str) -> Check:
        found = CATALOGUE.get(name) or self._packs().get(name)
        if found is None and is_composio_check_name(name):
            found = resolve_composio_check(self._db, self._workspace_id, name)
        if found is None and self._to_read:
            return gone(name)
        if found is None:
            raise KeyError(name)
        return found

    def __iter__(self) -> Iterator[str]:
        yield from CATALOGUE
        yield from self._packs()

    def __len__(self) -> int:
        return len(CATALOGUE) + len(self._packs())


def checks_here(db: Session, workspace_id: UUID) -> Mapping[str, Check]:
    return _Here(db, workspace_id, to_read=False)


def checks_to_read(db: Session, workspace_id: UUID, *, at_once: bool = False) -> Mapping[str, Check]:
    """``at_once``: read the packs now, for a caller whose session ends, or that goes on in another thread."""
    here = _Here(db, workspace_id, to_read=True)
    if at_once:
        len(here)
    return here
