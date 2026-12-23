"""Every change of a workspace's own prompt becomes a version (PRD-307 §4.3), whoever makes it and wherever.

``core.workspaces.audit_capture`` sees each change of ``agents``, ``personas`` and ``workflow_recipes`` as it is
saved, and hands the ones that may change words to :func:`words_changed`. A version is written in the change's own
transaction, so the words and their history can never disagree about what was saved. No writer has to remember to.

* **The first change** of a target begins its history: the words it replaced become version 1 (archived), the new
  words version 2 (live). Nothing is written for a target nobody has changed, so no upgrade fills these tables.
* **Words changed outside this** (SQL written by hand, a shared persona edited for every workspace) are recorded at
  the next change: the live version is compared with the words the change replaced.
* **A workspace persona's prompt** counts for every agent of the workspace that speaks with it.
* **Not a change:** a new step, a step or an agent that is gone, and an agent of no workspace (the marketplace's).

Where the install asks for a passing test, a change someone asked for is refused here instead (``gate``).
A version made live by ``versions`` is written there: the change it makes to the row is not recorded twice
(:func:`applying`).
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Tuple
from uuid import uuid4

from sqlalchemy import and_, func, insert, not_, select, update

from core.models.system_prompts import VERSION_ARCHIVED, VERSION_LIVE
from core.models.workspace_prompts import (
    ACTION_EDIT, AGENT_PERSONA, PLAYBOOK_STEP, WorkspacePromptVersion, of_target,
)
from core.workspaces.audit_actor import AGENT_ID, acting
from services.workspace_prompts.gate import PromptGateRefused, needs_a_passing_test, someone_asked
from services.workspace_prompts.words import persona_words, same_words, step_target_id, steps_with_words

BEFORE_HISTORY = "The words in use before their history began."
OUTSIDE_HISTORY = "Changed outside the history: recorded at the next change."
_APPLYING = "prd307_applying_words"
_VERSIONS = WorkspacePromptVersion.__table__

Values = Mapping[str, Any]
Changed = Tuple[str, Values, Values]  # (table, the row before, the row after; the columns the save had in memory)


@dataclass(frozen=True)
class WordsChange:
    """One target's words, before and after. ``before`` is None for a step that was not there."""

    kind: str
    target_id: str
    workspace_id: Any
    before: Optional[str]
    after: str
    agent_id: Optional[int] = None
    playbook_id: Optional[int] = None
    ships_with_automatos: bool = False  # Auto's new words are a personality of ours, not words of the workspace's


@contextmanager
def applying(db: Any) -> Iterator[None]:
    """Around a version being put in place by ``versions``, which writes its record itself. What the block changed
    is flushed inside it."""
    db.info[_APPLYING] = True
    try:
        yield
        db.flush()
    finally:
        db.info[_APPLYING] = False


def words_changed(db: Any, changed: Iterable[Changed]) -> None:
    """Record each change of words among ``changed``, in ``db``'s transaction. Raises ``PromptGateRefused`` for one
    that must pass its tests first; the save it is in then fails."""
    if db.info.get(_APPLYING):
        return
    readers = {"agents": _agent_change, "personas": _persona_changes, "workflow_recipes": _step_changes}
    for table, before, after in changed:
        for change in readers[table](db, before, after):
            _record(db, change)


# --- which words changed ---------------------------------------------------------------------------


def _agent_change(db: Any, before: Values, after: Values) -> List[WordsChange]:
    from core.models.core import Agent

    agents = Agent.__table__
    row = db.connection().execute(select(
        agents.c.id, agents.c.workspace_id, agents.c.is_system_agent, agents.c.persona_id,
        agents.c.custom_persona_prompt, agents.c.use_custom_persona).where(agents.c.id == after["id"])).mappings().first()
    if row is None or row["workspace_id"] is None:
        return []
    earlier = {**row, **{column: before[column] for column in after if column in row and column in before}}
    old, new = _persona_of(db, earlier), _persona_of(db, row)
    return [] if same_words(old, new) else [_of_agent(row, old, new)]


def _persona_of(db: Any, agent: Values) -> str:
    """What the agent's persona says, its assigned persona read by its id."""
    from core.models.personas import Persona

    personas, assigned = Persona.__table__, None
    if agent["persona_id"] is not None:
        assigned = db.connection().execute(
            select(personas.c.system_prompt).where(personas.c.id == agent["persona_id"])).scalar()
    return persona_words(agent["use_custom_persona"], agent["custom_persona_prompt"], assigned)


def _of_agent(row: Values, old: str, new: str) -> WordsChange:
    """The change of one agent's words. Auto's count as ours by what they say, never by the mode its row names: a
    persona given to Auto beside a preset's name is the workspace's own words."""
    from core.seeds.seed_auto_agent import is_shipped_persona

    return WordsChange(AGENT_PERSONA, str(row["id"]), row["workspace_id"], old, new, agent_id=row["id"],
                       ships_with_automatos=bool(row["is_system_agent"]) and is_shipped_persona(new))


def _persona_changes(db: Any, before: Values, after: Values) -> List[WordsChange]:
    """The agents of the workspace that speak with this persona of its own, locked: their words changed with it."""
    from core.models.core import Agent
    from core.models.personas import Persona

    personas, agents = Persona.__table__, Agent.__table__
    workspace_id = db.connection().execute(
        select(personas.c.workspace_id).where(personas.c.id == after["id"])).scalar()
    if workspace_id is None:  # a shared persona is the install's: each agent's next change records it
        return []
    own_words = and_(agents.c.use_custom_persona.is_(True),
                     func.coalesce(agents.c.custom_persona_prompt, "").regexp_match(r"\S"))
    rows = db.connection().execute(
        select(agents.c.id, agents.c.workspace_id, agents.c.is_system_agent)
        .where(agents.c.persona_id == after["id"], agents.c.workspace_id == workspace_id, not_(own_words))
        .order_by(agents.c.id).with_for_update(key_share=True)).mappings().all()
    old, new = persona_words(False, None, before["system_prompt"]), persona_words(False, None, after["system_prompt"])
    return [] if same_words(old, new) else [_of_agent(row, old, new) for row in rows]


def _step_changes(db: Any, before: Values, after: Values) -> List[WordsChange]:
    from core.models.core import WorkflowTemplate

    playbooks = WorkflowTemplate.__table__
    workspace_id = db.connection().execute(
        select(playbooks.c.workspace_id).where(playbooks.c.id == after["id"])).scalar()
    if workspace_id is None:
        return []
    old: Dict[str, str] = {step.key: step.prompt for step in steps_with_words(before["steps"])}
    return [WordsChange(PLAYBOOK_STEP, step_target_id(after["id"], step.key), workspace_id, old.get(step.key),
                        step.prompt, playbook_id=after["id"])
            for step in steps_with_words(after["steps"]) if not same_words(old.get(step.key), step.prompt)]


# --- the record ------------------------------------------------------------------------------------


def _record(db: Any, change: WordsChange) -> None:
    """The change as the target's new live version. The row it changed is locked by the change, so two changes of
    one target take turns."""
    here = and_(*of_target(_VERSIONS.c, change.workspace_id, change.kind, change.target_id))
    highest = db.connection().execute(select(func.max(_VERSIONS.c.version_number)).where(here)).scalar()
    if change.before is None and highest is None:  # a new step: its history begins when it is changed
        return
    began = highest is not None or bool((change.before or "").strip())
    if began and change.after.strip() and not change.ships_with_automatos:
        _refuse_untested(db, change.kind)
    live = db.connection().execute(
        select(_VERSIONS.c.version_number, _VERSIONS.c.content).where(here, _VERSIONS.c.status == VERSION_LIVE)).first()
    earlier = _earlier_words(change, live, began)
    if earlier is not None:
        highest = _add(db, change, (highest or 0) + 1, **earlier)
    db.connection().execute(update(_VERSIONS).where(here, _VERSIONS.c.status == VERSION_LIVE).values(status=VERSION_ARCHIVED))
    who = acting(db)
    by = {"made_live_by": who.user_id, "made_live_by_agent_id": who.details.get(AGENT_ID)}
    _add(db, change, (highest or 0) + 1, content=change.after, status=VERSION_LIVE, action=ACTION_EDIT,
         from_version=highest if earlier is not None else getattr(live, "version_number", None),
         made_live_at=datetime.utcnow(), without_test=True, created_by=by["made_live_by"],
         created_by_agent_id=by["made_live_by_agent_id"], **by)


def _refuse_untested(db: Any, kind: str) -> None:
    if needs_a_passing_test() and someone_asked(db):
        raise PromptGateRefused(kind)


def _earlier_words(change: WordsChange, live: Any, began: bool) -> Optional[Dict[str, Any]]:
    """The words the change replaced, as a version of their own, when no version holds them yet."""
    if live is None:
        note = BEFORE_HISTORY if began and change.before is not None else None
    else:
        note = None if same_words(live.content, change.before) else OUTSIDE_HISTORY
    return None if note is None else {"content": change.before or "", "status": VERSION_ARCHIVED, "change_note": note}


def _add(db: Any, change: WordsChange, number: int, **values: Any) -> int:
    """One version row, written past the session: this runs while the session is saving. Its number."""
    db.connection().execute(insert(_VERSIONS).values(
        id=uuid4(), workspace_id=change.workspace_id, target_kind=change.kind, target_id=change.target_id,
        agent_id=change.agent_id, playbook_id=change.playbook_id, version_number=number, created_at=datetime.utcnow(),
        **{"without_test": False, **values}))
    return number


__all__ = ["BEFORE_HISTORY", "OUTSIDE_HISTORY", "WordsChange", "applying", "words_changed"]
