"""A Marketplace listing names its creator by display name, never by an email
address, and a Playbook card does not carry its trigger address or signing secret.

Listings are read by members of every workspace. Rows live in the
``db_session`` transaction and are rolled back with it.
"""
from __future__ import annotations

import json
import uuid
from types import SimpleNamespace as NS

import pytest

MEMBER = NS(user=None, workspace_id=uuid.uuid4())  # not an admin: approved items only
SCHEDULE = {"type": "webhook", "webhook_id": "example-trigger-id", "webhook_secret": "example-token",
            "timezone": "UTC"}
TOP = 2_000_000_000  # an install count above any other row, so a featured item is in the first page


@pytest.fixture
def shop(db_session):
    """Factory for a creator and an approved Marketplace agent or Playbook they made."""
    from core.models.core import Agent, User, WorkflowTemplate

    tag = uuid.uuid4().hex[:8]

    def _creator(name):
        creator = User(username=f"maker-{uuid.uuid4().hex[:8]}", email=f"maker-{uuid.uuid4().hex[:8]}@example.com",
                       name=name)
        db_session.add(creator)
        db_session.flush()
        return creator

    def _agent(creator, featured=False):
        agent = Agent(name=f"Listed agent {tag}", agent_type="custom", description="", status="active",
                      created_by="marketplace", owner_type="marketplace", owner_id="marketplace", is_approved=True,
                      is_featured=featured, install_count=TOP if featured else 0, original_creator_id=creator.id)
        db_session.add(agent)
        db_session.flush()
        return agent

    def _playbook(creator):
        playbook = WorkflowTemplate(name=f"Listed Playbook {tag}", template_id=f"mkt-{uuid.uuid4().hex[:8]}",
                                    description="Drafts posts", owner_type="marketplace", owner_id="marketplace",
                                    is_approved=True, is_featured=False, install_count=0, created_by="marketplace",
                                    tags=[], template_definition={"steps": []}, steps=[], version="1.0",
                                    schedule_config=dict(SCHEDULE), original_creator_id=creator.id)
        db_session.add(playbook)
        db_session.flush()
        return playbook

    return NS(db=db_session, tag=tag, creator=_creator, agent=_agent, playbook=_playbook)


def _listed(shop, kind, item_id):
    from api.marketplace import list_items

    items = list_items(type=kind, category=None, search=shop.tag, featured=None, limit=50, offset=0,
                       ctx=MEMBER, db=shop.db)
    return next(item for item in items if item.id == item_id)


def test_an_agent_card_names_its_creator_and_never_their_email(shop):
    named = shop.creator("Ada Maker")
    agent = shop.agent(named)

    card = _listed(shop, "agent", agent.id)

    assert card.creator_name == "Ada Maker"
    assert named.email not in json.dumps(card.model_dump(mode="json"))


def test_a_creator_with_no_display_name_is_shown_as_none_not_their_email(shop):
    unnamed = shop.creator(None)
    agent = shop.agent(unnamed)

    card = _listed(shop, "agent", agent.id)

    assert card.creator_name is None                                         # before: their email address


def test_a_playbook_card_names_its_creator_and_never_their_email(shop):
    named = shop.creator("Ada Maker")
    playbook = shop.playbook(named)

    card = _listed(shop, "recipe", playbook.id)

    assert card.creator_name == "Ada Maker"                                   # before: always the email
    assert named.email not in json.dumps(card.model_dump(mode="json"))


def test_the_item_detail_names_its_creator_and_never_their_email(shop):
    from api.marketplace import get_item

    named = shop.creator("Ada Maker")
    agent, playbook = shop.agent(named), shop.playbook(named)

    for kind, item in (("agent", agent), ("recipe", playbook)):
        detail = get_item(item.id, type=kind, ctx=MEMBER, db=shop.db)
        assert detail.creator_name == "Ada Maker"
        assert named.email not in json.dumps(detail.model_dump(mode="json"))


def test_a_featured_agent_names_its_creator_and_never_their_email(shop):
    from api.marketplace import get_featured

    named = shop.creator("Ada Maker")
    agent = shop.agent(named, featured=True)

    [card] = [item for item in get_featured(limit=20, ctx=MEMBER, db=shop.db) if item.id == agent.id]

    assert card.creator_name == "Ada Maker"                                   # before: the email
    assert named.email not in json.dumps(card.model_dump(mode="json"))


def test_a_playbook_card_carries_no_trigger_address_or_signing_secret(shop):
    playbook = shop.playbook(shop.creator("Ada Maker"))

    card = _listed(shop, "recipe", playbook.id)

    assert card.schedule_config == {"type": "webhook", "timezone": "UTC"}     # the rest stays
    shown = json.dumps(card.model_dump(mode="json"))
    assert "example-trigger-id" not in shown and "example-token" not in shown
    shop.db.refresh(playbook)
    assert playbook.schedule_config == SCHEDULE                               # the stored Playbook is untouched


def test_an_email_address_given_as_a_name_is_not_shown():
    from api.marketplace_listing_fields import creator_display_name

    assert creator_display_name(None, None, fallback="maker@example.com") is None
    assert creator_display_name(None, None, fallback="Automatos") == "Automatos"
    assert creator_display_name(None, None) is None


def test_a_display_name_with_an_at_sign_in_it_is_shown_and_an_address_is_not():
    from api.marketplace_listing_fields import creator_display_name

    assert creator_display_name(None, None, fallback="Ana @ Studio") == "Ana @ Studio"   # before: dropped
    assert creator_display_name(None, None, fallback=" ana.silva@example.com ") is None
    for holds_an_address in ("Ana <ana.silva@example.com>", "Ana ana.silva@example.com", "ana@example.com (Ana)"):
        assert creator_display_name(None, None, fallback=holds_an_address) is None
