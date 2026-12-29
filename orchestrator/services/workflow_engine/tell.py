"""PRD-320 US-207: a step that sends a message in the app, and does not wait.

Each person's notice is written in the same transaction that says the step is done. So after a crash there is either both or
neither, and the message goes once."""
from __future__ import annotations

from services.workflow_engine.format.spec import Step
from services.workflow_engine.moving import Moving
from services.workflow_engine.notices import LINK
from services.workflow_engine.people import People, addresses_in, find, put_in_the_bell

EVENT = "workflow_message"


def go(moving: Moving, step: Step) -> None:
    run, says = moving.run, str(moving.filled(step["says"], step["id"]))
    people = People(moving.members, find(moving.db, run.workspace_id, addresses_in(step["tell"])))
    told = sorted(person for person in moving.members.roles if people.fits_any(person, step["tell"]))
    missed = [source for source in step["tell"] if not any(people.fits_any(person, [source]) for person in moving.members.roles)]
    put_in_the_bell(moving.db, run.workspace_id, told, event=EVENT, link=(LINK, run.id), title=f"{run.title}: {run.about}", message=says)
    moving.done(step["id"], {"told": len(told)}, missed=missed)
