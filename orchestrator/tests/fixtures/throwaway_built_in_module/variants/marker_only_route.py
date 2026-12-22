"""A router whose route depends on a plain function that carries the authorization sweep's marker, set by hand:
only a gate the module's host made counts, so mounting it stops start-up."""

from fastapi import APIRouter, Depends

from core.auth.workspace_permission import PERMISSION_MARKER_ATTR

MODULE_ID = "acme.markeronly"
PATH = "/forged"


def forged_gate() -> None:
    """Looks like a permission gate to anything that reads attributes, and checks nothing."""
    return None


setattr(forged_gate, PERMISSION_MARKER_ATTR, f"{MODULE_ID}:write")


def register(host) -> None:
    """A POST whose only dependency is the hand-marked function."""
    router = APIRouter()

    @router.post(PATH, dependencies=[Depends(forged_gate)])
    def write_forged() -> dict:
        return {}

    host.add_routes(router)
