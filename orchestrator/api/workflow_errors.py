"""PRD-320: what the workflow routes answer when something cannot be done. Each message was written for the person who reads it."""
from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

from fastapi import HTTPException

from services.workflow_engine.answers import CannotAnswer, NoCard, NotYours
from services.workflow_engine.by_itself import CannotTurnItOn, NotOn
from services.workflow_engine.calls_in import DeliveryConflict, ForbiddenInEdition, NotAccepted, NotNow, NotSigned
from services.workflow_engine.webhook_deliveries import CannotReplay, NoDelivery
from services.workflow_engine.origin import KeptElsewhere
from services.workflow_engine.repository import CannotRead, Moved, NotLikeThis
from services.workflow_engine.confirm import CannotConfirm
from services.workflow_engine.control import CannotNow, NoRun
from services.workflow_engine.drafts import DraftClosed, NoDraft, NothingNew
from services.workflow_engine.format import BadWorkflow
from services.workflow_engine.format.edit import CannotEdit
from services.workflow_engine.format.errors import WrongType
from services.workflow_engine.format.safe_regex import RegexLimitError
from services.workflow_engine.standing import CannotTurnOn, NoRule
from services.workflow_engine.start import CannotStart
from services.workflow_engine.store import NameTaken, NotFound, OutOfDate

_STATUS = {
    NotFound: 404, NoRun: 404, NoCard: 404, NotYours: 403, BadWorkflow: 422, CannotStart: 422,
    NoDraft: 404, CannotEdit: 422, WrongType: 422, RegexLimitError: 422, NothingNew: 409, DraftClosed: 409,
    NameTaken: 409, OutOfDate: 409, CannotNow: 409, CannotAnswer: 409,
    CannotConfirm: 409, NoRule: 404, CannotTurnOn: 422,
    CannotTurnItOn: 409, KeptElsewhere: 409, NotLikeThis: 422, CannotRead: 502, Moved: 409, NotOn: 404,
    NotSigned: 401, ForbiddenInEdition: 403, NotNow: 503, NotAccepted: 422, DeliveryConflict: 409, NoDelivery: 404, CannotReplay: 409,
}


@contextmanager
def said_plainly() -> Iterator[None]:
    try:
        yield
    except tuple(_STATUS) as problem:
        raise HTTPException(status_code=_STATUS[type(problem)], detail=str(problem)) from problem
