"""A Playbook submitted to the Marketplace, and the copy a workspace installs from a listing or from a
package, carry no trigger address, no signing secret and no schedule from the Playbook they were made from:
``schedule_config`` starts empty on each. The rest of the Playbook still travels.

Database-free: the submit's ``services.playbook_marketplace._listing_of`` only builds the row (the route and
the platform action both submit through it), and the install's ``_cloned_row`` and the package installer's
``_clone_recipe_to_workspace`` are driven with a stand-in session and a stand-in for the free-template-id
lookup (its own subject is tested elsewhere).
"""
from __future__ import annotations

import uuid
from unittest.mock import MagicMock

import services.package_installer as package_installer
from core.models.core import WorkflowTemplate
from services import playbook_marketplace

TRIGGERED = {
    "type": "trigger",
    "trigger_config": {"source": "webhook"},
    "webhook_id": "example-webhook-id",
    "webhook_secret": "example-secret",
}
STEPS = [{"step_id": "s1", "order": 1, "prompt_template": "Say hello."}]
MADE_BY = "member@example.com"


def _playbook(**fields) -> WorkflowTemplate:
    return WorkflowTemplate(id=7, name="Inbox triage", description="Sorts the inbox.",
                            template_definition={}, tags=["email"], steps=STEPS,
                            schedule_config=dict(TRIGGERED), version="1.0", **fields)


def test_a_playbook_submitted_to_the_marketplace_carries_no_trigger_address_secret_or_schedule():
    source = _playbook(template_id="inbox-triage", owner_type="workspace")

    listing = playbook_marketplace._listing_of(source, None, False, MADE_BY, None, None)

    assert listing.schedule_config is None
    assert listing.steps == STEPS and listing.owner_type == "marketplace"
    assert source.schedule_config == TRIGGERED


def test_an_install_from_a_listing_starts_with_no_trigger_or_schedule_of_its_own(monkeypatch):
    monkeypatch.setattr(package_installer, "free_template_id", lambda db, base, workspace_id: base)
    listing = _playbook(template_id="marketplace-inbox-triage-1", owner_type="marketplace")
    workspace_id = uuid.uuid4()

    copy = playbook_marketplace._cloned_row(MagicMock(), workspace_id, listing, "Inbox triage", None, MADE_BY)

    assert copy.schedule_config is None
    assert copy.steps == STEPS and copy.workspace_id == workspace_id and copy.owner_type == "workspace"
    assert listing.schedule_config == TRIGGERED


def test_a_package_playbook_installs_with_no_trigger_or_schedule_of_its_own(monkeypatch):
    monkeypatch.setattr(package_installer, "free_template_id", lambda db, base, workspace_id: base)
    listing = _playbook(template_id="marketplace-inbox-triage-2", owner_type="marketplace")
    workspace_id = uuid.uuid4()

    copy, _name = package_installer._clone_recipe_to_workspace(MagicMock(), workspace_id, listing)

    assert copy.schedule_config is None
    assert copy.steps == STEPS and copy.workspace_id == workspace_id and copy.owner_type == "workspace"
    assert listing.schedule_config == TRIGGERED
