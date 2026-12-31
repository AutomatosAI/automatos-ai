"""Every "Open" on a change's timeline opens a page that exists, at a part of it that exists.

The stages carry web addresses the server writes, so nothing in the browser's own checks sees one go stale: two of
them opened a page that was not there. The addresses are read against ``frontend/app`` and the ids in its panels.
"""
from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit
from uuid import uuid4

import pytest

from services.pdlc import timeline

FRONTEND = Path(__file__).resolve().parents[2] / "frontend"
RUN_ID, APP_ID, WORKFLOW_ID = str(uuid4()), uuid4(), str(uuid4())


def _blueprint(workflow_ids):
    return SimpleNamespace(
        id=uuid4(), app_id=APP_ID, status=timeline.BLUEPRINT_STATUS_ACTIVE, companion_workflow_ids=workflow_ids,
    )


def _page_exists(path: str) -> bool:
    """Whether ``frontend/app`` has a page for ``path``; a ``[name]`` folder takes any one part."""
    folders = [FRONTEND / "app"]
    for part in path.strip("/").split("/"):
        folders = [
            child for folder in folders for child in folder.iterdir()
            if child.is_dir() and (child.name == part or re.fullmatch(r"\[\w+\]", child.name))
        ]
    return any((folder / "page.tsx").is_file() for folder in folders)


def _part_exists(fragment: str) -> bool:
    """Whether a PDLC panel draws an element with this id."""
    wanted = fragment.replace(str(APP_ID), "${appId}")
    panels = "".join(path.read_text() for path in (FRONTEND / "components" / "pdlc").glob("*.tsx"))
    return f'id="{wanted}"' in panels or f"`{wanted}`" in panels


STAGES = {
    "spec": lambda: timeline._spec_stage(RUN_ID, {"spec_deliverable_id": "spec-1"}),
    "review": lambda: timeline._pr_and_review_stages(
        RUN_ID, SimpleNamespace(state="running", facts={}, record={}), {}, {},
    )[1],
    "blueprint with a workflow": lambda: timeline._blueprint_stage(_blueprint({"prod": WORKFLOW_ID}), None),
    "blueprint without one": lambda: timeline._blueprint_stage(_blueprint({}), None),
    "learnings": lambda: timeline._learnings_stage([], 3),
}


@pytest.mark.parametrize("stage", STAGES)
def test_a_stage_opens_a_page_and_a_part_that_exist(stage):
    where = urlsplit(STAGES[stage]()["href"])
    assert _page_exists(where.path), where.path
    assert not where.fragment or _part_exists(where.fragment), where.fragment


def test_the_companion_workflow_opens_that_workflow():
    href = timeline._blueprint_stage(_blueprint({"prod": WORKFLOW_ID}), None)["href"]
    assert href == f"/assignments?tab=workflows&workflow={WORKFLOW_ID}"


@pytest.mark.parametrize("stage", [
    lambda: timeline._spec_stage(RUN_ID, {}),
    lambda: timeline._blueprint_stage(None, str(uuid4())),
    lambda: timeline._blueprint_stage(None, None),
    lambda: timeline._learnings_stage([], 0),
])
def test_a_stage_with_nothing_to_show_has_no_link(stage):
    assert stage()["href"] is None
