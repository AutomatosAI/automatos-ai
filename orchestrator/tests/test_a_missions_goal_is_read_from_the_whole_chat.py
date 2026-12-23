"""23 Dec 2026: a mission's goal is held against the whole chat, not the owner's latest two messages.

The owner asked Auto for an agent team, and the turn failed (no model key). They added the key,
said "Hey", and Auto wrote the plan. "Yes this is great let's do it." Every platform_create_mission
after it was refused (NOT_THEIR_GOAL), six times: their latest two messages were that and "Hey", so
no goal could pass, their own request word for word included. Asked then to do it "without a
mission", Auto called for one twice more.

The chat here has the same shape, message for message, about a shop; it is stored as rows, and the
check reads it itself.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from types import SimpleNamespace as NS
from uuid import UUID, uuid4

import pytest

ASKED = ("Auto can you build me an agent team to run our roastery, I would like a Stock agent, Orders agent, "
         "Wholesale agent to sit along side the Analyst and Content Creator. Lets also add an Operations manager. \n\n"
         "Please add personas and a model you feel suits each agents role, they will be our experts in each area and "
         "read the shop system which ill connect later. \n\nThen we need sales dashboards also. \n\nGet started")
NO_KEY = "⚠️ Auto can't answer. No API key for this model: add a key in Settings → Models."
PLAN = ("Hey, good to hear from you. I'm Auto.\n\nHere's what I'd set up:\n\n"
        "- **Operations Manager**: oversees the team and coordinates problems\n"
        "- **Stock agent**: green beans, reorder levels and spoilage\n"
        "- **Orders agent**: late parcels, refunds and couriers\n"
        "- **Wholesale agent**: cafe accounts, invoices and price lists\n"
        "- **Sales dashboards**: built to show the shop's health at a glance\n\nShall I go ahead and build this?")
AGREED = "Yes this is great let's do it."
AUTOS_GOAL = ("Operations Manager coordinates problems. Stock agent: green beans, reorder levels, spoilage. Orders agent: "
              "late parcels, refunds, couriers. Wholesale agent: cafe accounts, invoices, price lists.")
WITHOUT_ONE = "That's wrong, you should be able to create missions. \n\nCan you try to do the task without a mission?"
UNRELATED = "Research our top 5 competitors, analyze their pricing, features, and market positioning."
STARTED = datetime(2026, 12, 23, 10, 33)
THE_CHAT = (("user", ASKED), ("assistant", NO_KEY), ("user", "Hey"), ("assistant", PLAN), ("user", AGREED))


@pytest.fixture
def chat(db_session, seed_workspace):
    """A workspace, and ``say``: a new chat of these (role, text) messages, a minute apart; its id."""
    from consumers.chatbot.turn_errors import TURN_ERROR_ORIGIN
    from core.models.core import Chat, Message, User

    ws, tag = UUID(seed_workspace()), uuid4().hex[:10]
    owner = User(username=f"goal-{tag}", email=f"goal-{tag}@example.invalid", is_active=True)
    db_session.add(owner)
    db_session.flush()

    def say(*messages):
        row = Chat(user_id=owner.id, workspace_id=ws, title="Roastery team")
        db_session.add(row)
        db_session.flush()
        for minute, (role, text) in enumerate(messages):
            source = {"origin": TURN_ERROR_ORIGIN} if text == NO_KEY else None
            db_session.add(Message(chat_id=row.id, workspace_id=ws, role=role, source=source,
                                   parts=[{"type": "text", "text": text}], created_at=STARTED + timedelta(minutes=minute)))
        db_session.flush()
        return row.id

    return NS(db=db_session, ws=ws, say=say)


def _refusal(chat, goal, *messages):
    """The answer to Auto's call in a chat of ``messages``, before the owner's card: None when the card is raised."""
    from modules.tools.discovery.mission_create_checks import refused_before_the_mission_card

    params = {"goal": goal, "_origin_chat_id": str(chat.say(*messages))}
    refused = refused_before_the_mission_card(chat.db, chat.ws, "platform_create_mission", params)
    return refused and refused["error"]


def test_the_owners_own_request_from_four_messages_back_is_their_goal(chat):
    assert _refusal(chat, ASKED, *THE_CHAT) is None                      # 23 Dec: "none of it is in their words"


def test_the_plan_the_owner_took_up_is_their_goal(chat):
    """Said to a request that names none of it, so only Auto's reply holds the goal."""
    said = (("user", "What would you add here?"), ("assistant", PLAN), ("user", AGREED))

    assert _refusal(chat, AUTOS_GOAL, *said) is None


@pytest.mark.parametrize("latest", ["Hmm, what does that cost?", "I'm not sure, what does that cost?",
                                    "No, don't do it."])
def test_a_plan_the_owner_did_not_take_up_is_not_their_goal(chat, latest):
    said = (("user", "What would you add here?"), ("assistant", PLAN), ("user", latest))

    assert "isn't what the owner asked for" in _refusal(chat, AUTOS_GOAL, *said)


def test_a_goal_nobody_in_the_chat_spoke_of_is_still_refused(chat):
    """F289's rule holds over the longer read: #0437 was the example goal in Auto's own skill."""
    refusal = _refusal(chat, UNRELATED, *THE_CHAT)

    assert "isn't what the owner asked for" in refusal
    assert "none of" not in refusal                                      # it says what is true: too little of it


def test_stray_words_of_a_long_chat_do_not_make_a_goal_theirs(chat):
    said = (("user", "What is the pricing of the top plan on the market?"), ("assistant", "It is £40 a month."),
            ("user", "Thanks. Pause the newsletter."), ("assistant", "Shall I pause it now?"), ("user", "Yes, go ahead"))

    assert "isn't what the owner asked for" in _refusal(chat, UNRELATED, *said)


def test_a_keys_turn_reads_no_more_of_the_chat_than_before(chat, monkeypatch):
    from core.security import surface

    monkeypatch.setattr(surface, "keyed_turn", lambda: True)

    assert "isn't what the owner asked for" in _refusal(chat, ASKED, *THE_CHAT)


def test_another_chats_request_is_not_this_chats(chat):
    chat.say(("user", ASKED))

    assert "isn't what the owner asked for" in _refusal(chat, ASKED, ("user", "Hey"), ("user", "Are you there?"))


@pytest.mark.parametrize("latest", [
    WITHOUT_ONE,
    "Don’t make a mission, just add the four agents.",
    "Do it here please, without using a mission",
    "Do it without a mission and tell me when it is done",
    "I'm not technical, so please add the agents without a mission.",
    "Don't start a mission until I approve. Add the agents without a mission now.",
])
def test_the_owner_asking_for_no_mission_gets_none_and_the_work_done(chat, latest):
    refusal = _refusal(chat, ASKED, *THE_CHAT, ("user", latest))

    assert "without a mission" in refusal and "with your own tools" in refusal


@pytest.mark.parametrize("latest", [
    "Don't start a mission until I have seen the plan.",                 # a plan waits for them: that is a mission
    "It should not have run without a mission. Start a mission for it.",
    "Write the launch page without a mission statement.",
    "I don't want a mission control screen, only the dashboards.",
    "Don't start a mission with the Analyst in it, use the Content Creator.",
    "Why did it run without a mission?",
    "Don't do this without a mission.",
    "Please do not, honestly, run this without a mission.",
    "It did that without a mission. Can you set it up as a mission this time?",
    AGREED,
])
def test_words_that_ask_for_no_such_thing_still_make_one(chat, latest):
    assert _refusal(chat, ASKED, *THE_CHAT, ("user", latest)) is None
