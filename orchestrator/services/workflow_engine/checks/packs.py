"""The checks that a workspace's API packs offer (US-303). The pack says what each call is, and this is the same for all of them.

A pack is offered when whoever installed it said that workflows may use it, or when a module that is on here brought it. A call
goes through the pack's own runner, with its key, its caps and its audit row."""
from __future__ import annotations

import asyncio
import hashlib
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional
from uuid import UUID

from sqlalchemy.orm import Session

from modules.policy.roles import workspace_has_permission
from modules.tools.partner import client, limits, runner, shape
from modules.tools.partner.offer import module_state, partner_tools_enabled
from modules.tools.partner.pack import BODY_KEY, OPERATION_KEY, Operation, Tool
from modules.tools.partner.pack_check import Asks, PackCheck, Part, Who, has, input_schemas, values_at
from modules.tools.partner.store import InstalledPack, installed_packs
from services.workflow_engine.checks.base import Answer, Call, Check, CheckFailed, NoAnswer, Ticket
from services.workflow_engine.format import kinds
from services.workflow_engine.format.spec import ROLES, CheckSpec

logger = logging.getLogger(__name__)

_KINDS = {"string": kinds.TEXT, "integer": kinds.NUMBER, "number": kinds.NUMBER, "boolean": kinds.YES_NO}
CALL_SECONDS = client.TOTAL_SECONDS + 5
# The record and, side by side, who set its status and which account is ours.
TICKET_SECONDS = 2 * client.TOTAL_SECONDS + 5
# The other side was not reached, or was too busy.
_TRY_AGAIN = frozenset({client.TIMED_OUT, client.UNREACHABLE, client.UNREADABLE, runner.RATE_LIMITED, runner.AUDIT_FAILED, runner.FAILED,
                        limits.RATE_LIMITED_LOCAL, limits.CONCURRENCY_LIMITED})
# The call was sent, and what came back does not say what became of it.
_SENT = _TRY_AGAIN | {client.REDIRECT_REFUSED, client.RESPONSE_TOO_LARGE, shape.UNEXPECTED_ANSWER, shape.ANSWER_TOO_LARGE}
SERVER_FAULT = 500
CHANGED_SINCE = "What it says was changed after its status was set, so it does not count. Set the status again"


def offered(db: Session, workspace_id: UUID) -> Mapping[str, Check]:
    if not partner_tools_enabled():
        return {}
    found: Dict[str, Check] = {}
    for installed in installed_packs(db, workspace_id):
        reads_only = _may_only_read(db, workspace_id, installed)
        if reads_only is None:
            continue
        for tool in installed.pack.tools:
            for operation in tool.operations:
                if operation.check is not None and not (reads_only and operation.check.permission):
                    found.update(_named(_Offered(installed, tool, operation, operation.check)))
    return found


def _may_only_read(db: Session, workspace_id: UUID, installed: InstalledPack) -> Optional[bool]:
    """None when workflows may not use the pack at all."""
    if installed.module_id is None:
        return False if installed.workflows else None
    state = module_state(db, workspace_id, installed.module_id)
    return None if state is None else bool(state.read_only)


def _named(one: "_Offered") -> Dict[str, Check]:
    permission = one.check.permission
    if permission is not None and not any(workspace_has_permission(role, permission) for role in ROLES):
        logger.warning("[workflows] the check %s needs %s, which nobody has; it is not offered", one.name, permission)
        return {}
    return {one.name: one.as_check()}


@dataclass(frozen=True)
class _Offered:
    """One operation of an installed pack, as a check."""

    installed: InstalledPack
    tool: Tool
    operation: Operation
    check: PackCheck

    @property
    def name(self) -> str:
        return f"{self.installed.pack.name}.{self.operation.name.replace('_', '-')}"

    def as_check(self) -> Check:
        check = self.check
        spec = CheckSpec(takes={name: _kind_of(schema) for name, schema in input_schemas(self.operation).items()},
                         gives={name: part.kind for name, part in check.gives.items()}, changes=check.permission is not None,
                         ticket=check.ticket is not None)
        return Check(spec, check.title, check.says, self.do, self.already if check.already else None, check.permission,
                     CALL_SECONDS if check.ticket is None else TICKET_SECONDS, looks=check.permission is None,
                     ticket=self.ticket if check.ticket else None, source=self._source)

    def _source(self) -> Mapping[str, Any]:
        """Which pack, and which account, gave an answer. A pack can be installed again and read something else as a yes."""
        pack = self.installed.pack
        return {"pack": pack.name, "version": pack.version, "digest": hashlib.sha256(pack.model_dump_json().encode()).hexdigest(),
                "credential": self.installed.credential_id}

    # --- the calls

    async def do(self, call: Call) -> Answer:
        return self._parts(await self._record(call), {name: part.path for name, part in self.check.gives.items()})

    async def already(self, call: Call) -> Optional[Answer]:
        assert self.check.already is not None  # ``as_check`` names this only then
        found = _one(await self._ask(self.check.already, call, None))
        return self._parts(found, self.check.already.gives) if has(found, self.check.already.when) else None

    async def ticket(self, call: Call) -> Ticket:
        assert self.check.ticket is not None  # ``as_check`` names this only then
        record = await self._record(call)
        by, own = await asyncio.gather(self._accounts(self.check.ticket.set_by, call, record),
                                       self._accounts(self.check.ticket.own_account, call, record))
        if len(own) != 1:
            raise CheckFailed("It does not say which account this workspace signs in with, so nobody can tell whether the status is its own")
        says = [str(value) for path in self.check.ticket.says for value in values_at(record, path) if value is not None]
        return Ticket(self._parts(record, {name: part.path for name, part in self.check.gives.items()}),
                      "\n".join([*says, *(str(call.inputs[name]) for name in self.check.matches)]), set_by=by, ours=own[0])

    async def _accounts(self, who: Who, call: Call, record: Any) -> List[str]:
        """Whom ``who`` means, each once. Empty when that cannot be told."""
        result = await self._ask(who, call, record)
        rows = result["data"] if isinstance(result["data"], list) else [result["data"]]
        for row in rows if who.not_after else ():
            if has(row, who.where):
                break
            if any(has(row, {path: value}) for path, values in who.not_after.items() for value in values):
                raise CheckFailed(CHANGED_SINCE)
        found = [str(value) for row in rows if has(row, who.where) for value in values_at(row, who.path) if value not in (None, "")]
        if who.newest_first:
            return found[:1]
        return [] if result["metadata"]["truncated"] else list(dict.fromkeys(found))

    async def _record(self, call: Call) -> Any:
        takes = input_schemas(self.operation)
        in_body = set((self.operation.body or {}).get("required", ()))
        given = {name: call.inputs[name] for name in takes}
        arguments = {name: value for name, value in given.items() if name not in in_body}
        if self.operation.body is not None:
            arguments[BODY_KEY] = {name: value for name, value in given.items() if name in in_body}
        result = await self._run(self.operation, arguments, call)
        if result["data"] is None and self.check.permission is not None and (self.check.gives or self.check.matches):
            # It was accepted, and does not say what came of it. Asking whether the change is there does.
            raise NoAnswer("It accepted the change, and did not say what came of it")
        record = _one(result)
        for name, path in self.check.matches.items():
            said = [str(value) for value in values_at(record, path)]
            if [one.casefold() for one in said] != [str(call.inputs[name]).casefold()]:
                raise CheckFailed(f"It answered with another record: {name} is {', '.join(said) or 'missing'}")
        return record

    async def _ask(self, asks: Asks, call: Call, record: Any) -> Mapping[str, Any]:
        operation = next(one for one in self.tool.operations if one.name == asks.operation)
        fields = {name: next(iter(values_at(record, path)), None) for name, path in asks.fields.items()}
        if missing := [asks.fields[name] for name, value in fields.items() if value in (None, "")]:
            raise CheckFailed(f"The answer has no {', '.join(missing)}")
        return await self._run(operation, {**{name: call.inputs[given] for name, given in asks.inputs.items()}, **fields}, call)

    async def _run(self, operation: Operation, arguments: Mapping[str, Any], call: Call) -> Mapping[str, Any]:
        named = {**arguments, OPERATION_KEY: operation.name} if len(self.tool.operations) > 1 else dict(arguments)
        result = await runner.run(runner.resolved(self.installed, self.tool), named, workspace_id=call.workspace_id, agent_id=None,
                                  acting_user_id=str(call.acts_for) if call.acts_for is not None else None)
        if not result.get("success"):
            raise _why(result, changes=operation.method != "GET")
        return result

    def _parts(self, record: Any, paths: Mapping[str, str]) -> Answer:
        return {name: _value(self.check.gives[name], record, path) for name, path in paths.items()}


def _why(result: Mapping[str, Any], *, changes: bool) -> Exception:
    """Whether it was refused, or nobody can say. A change that was sent and that no 4xx refused may be there."""
    code, status, said = result.get("error_code"), result.get("status_code"), str(result.get("error"))
    unsure = code in (_SENT if changes else _TRY_AGAIN) or status is not None and status >= SERVER_FAULT
    return NoAnswer(said) if unsure else CheckFailed(said)


def _kind_of(schema: Mapping[str, Any]) -> Any:
    return {kinds.ONE_OF: list(schema["enum"])} if schema.get("enum") else _KINDS[schema["type"]]


def _one(result: Mapping[str, Any]) -> Any:
    """The record. Some systems answer with a list also when one record is asked for."""
    data = result["data"]
    if not isinstance(data, list):
        return data
    if len(data) != 1 or result["metadata"]["truncated"]:
        raise CheckFailed("There is no such record" if not data else "More than one record fits")
    return data[0]


def _value(part: Part, record: Any, path: str) -> Any:
    found = next(iter(values_at(record, path)), None)
    if part.kind == kinds.TEXT:
        return "" if found is None else str(found)
    if found in (None, ""):
        raise CheckFailed(f"The answer has no {path}")
    try:
        return _moment(str(found), part.utc) if part.kind == kinds.TIME else kinds.fit(found, part.kind, path)
    except ValueError as problem:
        raise CheckFailed(f"{path} is not {kinds.said(part.kind)}: {found!s:.80}") from problem


def _moment(said: str, utc: bool) -> str:
    when = datetime.fromisoformat(said)
    if when.tzinfo is None and utc:
        when = when.replace(tzinfo=timezone.utc)
    return kinds.as_time(when).isoformat()
