"""Why something did not start, for the person who asked: who does what, and where. What an exception says goes to the log."""
from __future__ import annotations

import logging
import re
from typing import Mapping, Tuple

from sqlalchemy.orm import Session

from core.models.workflow_definitions import WorkflowDefinition
from services.pdlc.plain_text import plain
from services.workflow_engine import confirm, people, store
from services.workflow_engine.checks import checks_to_read

logger = logging.getLogger(__name__)

NO_APP, NO_CHANGE, NO_TICKET = "There is no such app here.", "There is no such change here.", "There is no such ticket here."
NOT_AN_ADDRESS = (
    "That is not the address of a change on GitHub. Open the change on GitHub and copy its address. It looks like "
    "https://github.com/acme/portal/pull/42.")
NO_ADDRESS = "Give the address of the change on GitHub, or the name of its repository and the number of the change."
NOT_A_REPOSITORY = "That is not the name of a repository. It looks like acme/portal."
NOT_THAT_VERSION = "We don't know that version of the change. Start again from the list of open changes."
IT_MOVED = "It was changed on GitHub a moment ago, so this is not its newest version any more. Look at the new one, and start again."
WRITTEN_WRONG = "it is not written in the right way"
ONLY_ADMINS = (
    "Only an owner or admin may set the commands, the time limit and the safety rules of an app. Ask one of them, or leave those as they are.")

# What each built-in workflow is about, for whoever has to agree to it.
_ABOUT: Mapping[str, str] = {
    "prove-pull-request": "how checks work here", "take-ticket-to-merge": "how tickets are built here", "release-a-build": "how releases work here",
}


def second_person(db: Session, found: WorkflowDefinition, actor: int) -> str:
    """The workflow is new, or it changed, and nobody but its writer has agreed to it yet."""
    saved, members = store.version(db, found), people.members_of(db, found.workspace_id)
    wrote = store.wrote(db, found, saved, checks_to_read(db, found.workspace_id))
    how = f"open Assignments, then Workflows, then “{found.title}”, and press “Let version {saved.version} run”"
    about = _ABOUT.get(found.name, "how reviews work here")
    no = confirm.why_not(members, saved, wrote, actor)
    if no is None:
        return f"First someone has to agree to {about}. You can do that: {how}. Then try again."
    if no == confirm.NOBODY_ELSE:
        return (f"First someone else has to agree to {about}, and nobody else here may do that yet. An owner or admin has to add someone who may: "
                "an editor or an admin.")
    return f"First someone else has to agree to {about}. Any editor, admin or owner other than {confirm.names_of(db, wrote)} can do that: {how}. Then try again."


def archived(title: str) -> str:
    return f"“{title}” is archived in this workspace. Someone has to bring it back first: open Assignments, then Workflows."


def switched_off(source: str) -> str:
    """``source``: what switched PDLC off (``prove_pr._resolve_enablement``)."""
    if source == "module":
        return "PDLC is switched off in this workspace. An owner or admin can look at it under Settings, then Modules."
    if source == "sandbox_capability":
        return "No app is connected here yet. Connect one on the Apps page first."
    return "PDLC is switched off in this workspace. Ask an owner or admin to switch it on."


# --- a setting of an app that can't be used ----------------------------------------------------------------------------------------

_FIELDS: Mapping[str, str] = {
    "setup_command": "the command that sets the app up", "check_command": "the command that runs its tests",
    "junit_report_path": "the place where its tests write their results", "name": "the name of the app",
    "package_mirror_url": "the address of the package mirror", "sandbox_image": "the image that its tests run in",
    "sandbox_mode": "the setting that says where its tests run",
}
_WHY: Tuple[Tuple[str, str], ...] = (
    ("secret", "it looks like it has a password or a key in it"), ("shell", "it uses something that we don't allow, such as $(…) or a pipe into a shell"),
    ("exceeds", "it is too long"), ("empty", "it is empty"), ("must be a relative", "it has to be inside the repository"), ("must not escape", "it has to be inside the repository"),
)
_FIELD = re.compile(r"^(?:Every )?([a-z_]+(?:\.[a-z_]+)?) ")


def setting(problem: Exception, name: str = "") -> str:
    """Which setting can't be used, and why. The messages of ``app_yaml`` begin with the setting's name."""
    said = str(problem)
    logger.info("[pdlc] a setting of an app was refused: %s", said)
    found = _FIELD.match(said)
    name = name or (found.group(1) if found else "")
    if name == "folder":
        return "The folder has to be one inside the repository, such as web. A single dot means all of it."
    if name in ("branch", "default_branch"):
        return "That can't be the name of a branch. Most repositories call their main one main."
    if name:
        called = _FIELDS.get(name) or f"the setting “{name.replace('_', ' ').replace('.', ': ')}”"
        return f"We can't use {called}: {next((why for part, why in _WHY if part in said), WRITTEN_WRONG)}. Change it, and try again."
    return "We can't use one of the settings. Check them, and try again."


def settings_file(problem: Exception) -> str:
    """The repository has a file with our settings, and there is a mistake in it."""
    logger.info("[pdlc] the settings file of a repository was refused: %s", problem)
    return f"The file .automatos/app.yaml in this repository has a mistake, and whoever works on its code has to put it right. It is this: “{plain(problem, 200)}”."


__all__ = ["archived", "second_person", "setting", "settings_file", "switched_off"]
