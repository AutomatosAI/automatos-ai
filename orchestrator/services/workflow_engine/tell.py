"""PRD-320 US-207: a step that sends a message in the app, and does not wait.

Each person's notice is written in the same transaction that says the step is done. So after a crash there is either both or
neither, and the message goes once. It goes to nobody's phone, channel or email: a workspace's channel would show it to people
the file does not name."""
from __future__ import annotations

from sqlalchemy import text

from core.services.notification_columns import fit_columns
from services.workflow_engine.format.spec import Step
from services.workflow_engine.moving import Moving
from services.workflow_engine.notices import LINK
from services.workflow_engine.people import People, addresses_in, find

EVENT = "workflow_message"
_NOTICE = text("INSERT INTO notifications (workspace_id, user_id, event_type, title, message, link_type, link_id, status, created_at) "
               "VALUES (:ws, :person, :event_type, :title, :message, :link_type, :link_id, :status, now())")


def go(moving: Moving, step: Step) -> None:
    run, says = moving.run, str(moving.filled(step["says"]))
    people = People(moving.members, find(moving.db, run.workspace_id, addresses_in(step["tell"])))
    told = sorted(person for person in moving.members.roles if people.fits_any(person, step["tell"]))
    missed = [source for source in step["tell"] if not any(people.fits_any(person, [source]) for person in moving.members.roles)]
    rows = [fit_columns({"ws": run.workspace_id, "person": person, "event_type": EVENT, "title": f"{run.title}: {run.about}", "message": says,
                         "link_type": LINK, "link_id": str(run.id), "status": "ok"}) for person in told]
    if rows:
        moving.db.execute(_NOTICE, rows)
    moving.done(step["id"], {"told": len(told)}, missed=missed)
