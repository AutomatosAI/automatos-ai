"""PRD-320: what the tests of the workflow engine share.

``World`` is a workspace on the real database, with people of each role, two agents and stand-in checks. Its sessions commit,
because the engine's promises are about what is saved, locked and seen by another worker. Deleting the workspace cleans up.

A stand-in check (``Outside``) is a system that can answer, fail, hang, or do the work and lose the answer."""
from __future__ import annotations

import asyncio
import inspect
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Mapping, Optional

import pytest
from sqlalchemy import text

import core.models  # noqa: F401  (registers every table on Base)
from core.models.approval_grants import ApprovalGrant, GrantStatus
from core.models.core import Agent, User
from core.models.orchestration import OrchestrationRun, OrchestrationTask
from core.models.orchestration_enums import ActorType, TaskState
from core.models.workflow_definitions import WorkflowRun
from core.models.workspaces import Workspace
from services.workflow_engine import answers, calls, cards, confirm, control, move, start, store
from services.workflow_engine.checks import catalogue, checks_here
from services.workflow_engine.checks.base import Call, Check, NoAnswer, Ticket
from services.workflow_engine.format.spec import CheckSpec

PEOPLE = {"owner": "owner", "admin": "admin", "admin2": "admin", "editor": "editor", "editor2": "editor", "viewer": "viewer"}
MANAGE = "workspace:manage"
HEAD = "name: {name}\ntitle: Take a change live\nabout: ${{repo}}#${{pull}}\nfacts: {{repo: text, pull: number}}\nstarts: {{by: hand}}\nsteps:\n"
FACTS = {"repo": "acme/shop", "pull": 12}


def flow(steps: str, name: str = "live") -> str:
    """A whole file with these steps. Each line of ``steps`` keeps its own indent."""
    return HEAD.format(name=name) + steps


@dataclass
class Outside:
    """Another system, with one thing in it that a change can make."""

    there: bool = False
    asked: List[str] = field(default_factory=list)
    calls: List[Call] = field(default_factory=list)
    answers: List[Any] = field(default_factory=list)
    loses_the_answer: bool = False
    cannot_say: Optional[Exception] = None
    ticket: Any = None

    async def read(self, call: Call) -> Mapping[str, Any]:
        self.calls.append(call)
        self.asked.append("read")
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(answer, Exception):
            raise answer
        if callable(answer):
            answer = answer(call)
            return await answer if inspect.isawaitable(answer) else answer
        return answer

    async def read_ticket(self, call: Call) -> Ticket:
        self.asked.append("ticket")
        if isinstance(self.ticket, Exception):
            raise self.ticket
        return self.ticket

    async def ticket_parts(self, call: Call) -> Mapping[str, Any]:
        return (await self.read_ticket(call)).gave

    async def already(self, call: Call) -> Optional[Mapping[str, Any]]:
        self.asked.append("already")
        if self.cannot_say is not None:
            raise self.cannot_say
        return {"commit": "abc"} if self.there else None

    async def change(self, call: Call) -> Mapping[str, Any]:
        self.calls.append(call)
        self.asked.append("do")
        self.there = True
        if self.loses_the_answer:
            raise NoAnswer("The line went dead")
        return {"commit": "abc"}

    async def undo(self, call: Call) -> Mapping[str, Any]:
        self.calls.append(call)
        self.asked.append("undo")
        self.there = False
        return {"commit": "abc"}


class World:
    def __init__(self, sessions: Callable[[], Any], outside_system: Outside) -> None:
        self.sessions, self.outside = sessions, outside_system
        self.later = timedelta(0)
        self.id = uuid.uuid4()
        self.people: Dict[str, int] = {}
        with sessions() as db:
            tag = self.id.hex[:8]
            users = {name: User(username=f"{name}-{tag}", email=f"{name}-{tag}@example.com", name=name.title(), is_active=True)
                     for name in (*PEOPLE, "stranger")}
            db.add_all(users.values())
            db.flush()
            self.people = {name: user.id for name, user in users.items()}
            db.add(Workspace(id=self.id, name="World", slug=f"world-{tag}", owner_id=self.people["owner"]))
            db.flush()
            for name, role in PEOPLE.items():
                db.execute(text("INSERT INTO workspace_members (workspace_id, user_id, role, is_active) VALUES (:ws, :person, :role, true)"),
                           {"ws": self.id, "person": self.people[name], "role": role})
            self.reviewer = self._agent(db, "Reviewer")
            self.writer = self._agent(db, "Writer")
            db.commit()

    def _agent(self, db: Any, name: str, **more: Any) -> int:
        agent = Agent(name=name, agent_type="custom", status="active", workspace_id=self.id, configuration=more)
        db.add(agent)
        db.flush()
        return agent.id

    def email(self, name: str) -> str:
        return f"{name}-{self.id.hex[:8]}@example.com"

    def remove(self) -> None:
        with self.sessions() as db:
            for table in ("workflow_definitions", "board_tasks", "orchestration_runs", "approval_grants", "agents", "workspace_members"):
                db.execute(text(f"DELETE FROM {table} WHERE workspace_id = :ws"), {"ws": self.id})
            db.execute(text("DELETE FROM workspaces WHERE id = :ws"), {"ws": self.id})
            db.execute(text("DELETE FROM users WHERE id = ANY(:people)"), {"people": list(self.people.values())})
            db.commit()

    # --- files and runs

    def save(self, source: str) -> uuid.UUID:
        with self.sessions() as db:
            saved = store.create(db, self.id, source, saved_by=self.people["editor"])
            found = saved.definition_id
            if confirm.waits(saved, store.body_of(saved), checks_here(db, self.id)):
                store.let_run(db, self.id, found, saved.version, self.people["admin2"])
            db.commit()
            return found

    def start(self, steps: str, by: str = "editor", facts: Optional[Dict[str, Any]] = None) -> uuid.UUID:
        definition = self.save(flow(steps, name=f"live-{uuid.uuid4().hex[:6]}"))
        with self.sessions() as db:
            person = self.people[by]
            run = start.start(db, self.id, definition, facts or FACTS, start.Starter(person, str(person)))
            db.commit()
            return run.id

    @property
    def now(self) -> datetime:
        return datetime.now(timezone.utc) + self.later

    def look(self, run_id: uuid.UUID) -> move.Moved:
        """One worker's look at the run. The calls it claims are not made."""
        with self.sessions() as db:
            return move.advance(db, run_id, now=self.now)

    def make(self, claim: Any) -> move.Moved:
        outcome = asyncio.run(calls.make(claim))
        with self.sessions() as db:
            return move.record_call(db, claim, outcome, now=self.now)

    def go(self, run_id: uuid.UUID) -> WorkflowRun:
        """Look, and make each call, until there is nothing more to do now."""
        claims = list(self.look(run_id).claims)
        while claims:
            claims += self.make(claims.pop(0)).claims
        return self.run(run_id)

    def run(self, run_id: uuid.UUID) -> WorkflowRun:
        with self.sessions() as db:
            found = db.get(WorkflowRun, run_id)
            db.expunge(found)
            return found

    def steps(self, run_id: uuid.UUID) -> Dict[str, str]:
        return {name: entry["state"] for name, entry in self.run(run_id).record.get("steps", {}).items()}

    def step(self, run_id: uuid.UUID, step_id: str) -> Dict[str, Any]:
        return self.run(run_id).record["steps"][step_id]

    # --- people

    def cards(self, run_id: uuid.UUID, step_id: str, *, open_only: bool = True) -> List[ApprovalGrant]:
        with self.sessions() as db:
            found = cards.cards_of(db, db.get(WorkflowRun, run_id), [step_id])
            db.expunge_all()
        return [card for card in found if not open_only or card.status == GrantStatus.PENDING.value]

    def answer(self, run_id: uuid.UUID, step_id: str, who: str, said: str = answers.YES, *, card: int = 0, **more: Any) -> int:
        card_id = self.cards(run_id, step_id)[card].id
        with self.sessions() as db:
            answers.answer(db, self.id, card_id, self.people[who], said, **more)
            db.commit()
        return card_id

    def runs_out(self, run_id: uuid.UUID, step_id: str) -> None:
        """Each yes of this step has run out, for the engine and for whoever answers."""
        ids = [card.id for card in self.cards(run_id, step_id, open_only=False) if card.status == GrantStatus.GRANTED.value]
        with self.sessions() as db:
            db.execute(text("UPDATE approval_grants SET expires_at = now() - interval '1 minute' WHERE id = ANY(:ids)"), {"ids": ids})
            db.commit()

    def take_back(self, card_id: int, who: str) -> None:
        with self.sessions() as db:
            answers.take_back(db, self.id, card_id, self.people[who])
            db.commit()

    def control(self, what: str, run_id: uuid.UUID, who: str = "editor") -> None:
        with self.sessions() as db:
            getattr(control, what)(db, self.id, run_id, self.people[who])
            db.commit()

    def role(self, who: str, role: Optional[str]) -> None:
        with self.sessions() as db:
            db.execute(text("UPDATE workspace_members SET role = COALESCE(:role, role), is_active = :here "
                            "WHERE workspace_id = :ws AND user_id = :person"),
                       {"role": role, "here": role is not None, "ws": self.id, "person": self.people[who]})
            db.commit()

    # --- the Mission underneath

    def mission(self, run_id: uuid.UUID) -> OrchestrationRun:
        with self.sessions() as db:
            found = db.get(OrchestrationRun, db.get(WorkflowRun, run_id).mission_id)
            db.expunge(found)
            return found

    def tasks(self, run_id: uuid.UUID) -> List[OrchestrationTask]:
        with self.sessions() as db:
            found = db.query(OrchestrationTask).filter(OrchestrationTask.run_id == db.get(WorkflowRun, run_id).mission_id
                                                       ).order_by(OrchestrationTask.created_at).all()
            db.expunge_all()
            return found

    def agent_ends(self, run_id: uuid.UUID, said: str = "", *, state: TaskState = TaskState.VERIFIED) -> None:
        """The newest agent step ends, as the dispatcher and the reconciler would leave it."""
        from services.orchestration_state import transition_task

        path = {TaskState.VERIFIED: ("ASSIGNED", "RUNNING", "COMPLETED", "VERIFYING", "VERIFIED"),
                TaskState.FAILED: ("ASSIGNED", "RUNNING", "FAILED")}[state]
        with self.sessions() as db:
            task = db.get(OrchestrationTask, self.tasks(run_id)[-1].id)
            task.output = said
            if state is TaskState.FAILED:
                task.failure_detail = said
            for each in path:
                transition_task(db, task, TaskState[each], ActorType.COORDINATOR, "test")
            db.commit()


READ = CheckSpec(takes={"repo": "text", "number": "number"}, gives={"tests": {"one_of": ["running", "passed", "failed"]}, "commit": "text"})
MERGE = CheckSpec(takes={"repo": "text", "number": "number"}, gives={"commit": "text"}, changes=True)
UNDO = CheckSpec(takes={"repo": "text", "number": "number"}, gives={"commit": "text"}, changes=True, reverses=("test.merge",))
TICKET = CheckSpec(takes={"change": "text"}, gives={"approval": "text", "kind": "text", "opens": "time", "closes": "time"}, ticket=True)
PASSED = {"tests": "passed", "commit": "abc"}


def checks(there: Outside) -> Dict[str, Check]:
    return {
        "test.ticket": Check(TICKET, "Read a change", "Read change {change}", there.ticket_parts, timeout_seconds=1, looks=True,
                             ticket=there.read_ticket),
        "test.read": Check(READ, "Look at a pull request", "Look at pull request {number} in {repo}", there.read, timeout_seconds=1),
        "test.merge": Check(MERGE, "Merge a pull request", "Merge pull request {number} in {repo}", there.change, there.already,
                            MANAGE, timeout_seconds=1),
        "test.unmerge": Check(UNDO, "Undo a merge", "Undo the merge of pull request {number} in {repo}", there.undo, there.already,
                              MANAGE, timeout_seconds=1),
    }


@pytest.fixture
def outside_system(monkeypatch: pytest.MonkeyPatch) -> Outside:
    there = Outside(answers=[PASSED])
    for name, check in checks(there).items():
        monkeypatch.setitem(catalogue._CHECKS, name, check)
    return there


# As alembic/versions/prd128_notifications.py makes it: a database that is built from the models has none.
_NOTICES = """CREATE TABLE notifications (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(), workspace_id UUID NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    user_id INTEGER REFERENCES users(id) ON DELETE CASCADE, event_type VARCHAR(50) NOT NULL, title VARCHAR(255) NOT NULL,
    message TEXT, link_type VARCHAR(30), link_id TEXT, agent_id INTEGER, agent_name VARCHAR(100),
    status VARCHAR(20) NOT NULL DEFAULT 'ok', read_at TIMESTAMPTZ, dismissed_at TIMESTAMPTZ, created_at TIMESTAMPTZ NOT NULL DEFAULT NOW())"""


@pytest.fixture(scope="module")
def bell():
    """The table that a notice in the app goes to. Saving a version that waits for a yes writes there. It is there for a whole file
    of tests, because dropping it waits for whatever still reads the database."""
    from core.database.database import SessionLocal

    with SessionLocal() as db:
        built = db.execute(text("SELECT to_regclass('notifications') IS NULL")).scalar()
        if built:
            db.execute(text(_NOTICES))
        db.commit()
    yield
    if built:
        with SessionLocal() as db:
            db.execute(text("DROP TABLE notifications"))
            db.commit()


@pytest.fixture
def world(outside_system: Outside, bell):
    from core.database.database import SessionLocal

    made = World(SessionLocal, outside_system)
    yield made
    made.remove()


@pytest.fixture
def notices(world: World):
    """What each person was told about a run: their name in this world, and the words. Their rows go with the workspace."""
    names = {number: name for name, number in world.people.items()}

    def told(run_id: uuid.UUID) -> List[Any]:
        with world.sessions() as db:
            rows = db.execute(text("SELECT user_id, message FROM notifications WHERE workspace_id = :ws AND link_id = :run"),
                              {"ws": world.id, "run": str(run_id)}).all()
        return sorted((names[person], said) for person, said in rows)
    return told
