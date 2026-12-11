"""PRD-299 wave 4 (marketplace-a): the pure pieces of what the Marketplace listings' actions give.

- every caller: a Playbook's type is ``playbook``; an agent's configuration has no session folder, partner packs
  or MCP servers, and a Playbook's timer no webhook id or secret; the listing given is not changed;
- a server key: each stored blob by its documented names, steps keeping their order, and no name, description or
  step text beside the listing's fields;
- a server key: the words of every listing in one block inside the outside-text mark, first in the answer, each
  listing named by its id and type, and the block's mark closed however long the words are.
"""
from __future__ import annotations

import json

from modules.tools.discovery import marketplace_items_key_view as view
from modules.tools.untrusted_output import BEGIN_MARKER, END_MARKER, EXTERNAL_SOURCE_KEY

PLAYBOOK = {
    "id": 4, "type": "recipe", "name": "Check-in", "description": "Checks the guests in.",
    "creator_name": "olive@example.invalid",
    "steps": [{"step_number": 1, "name": "Look", "agent_id": 9, "prompt_template": "Check the bookings.",
               "pre_exec": "make clean", "pre_exec_cwd": "/srv/front-desk"}, "not a step"],
    "inputs": {"guest": {"type": "string", "required": True, "description": "Who arrives.", "default": "x"}},
    "outputs": {"room": {"type": "string", "example": "12B"}},
    "execution_config": {"mode": "sequential", "max_retries": 2, "api_key_ref": "vault:front-desk"},
    "schedule_config": {"type": "cron", "cron_expression": "0 9 * * 1", "timezone": "Europe/Lisbon",
                        "webhook_id": "wh-1", "webhook_secret": "not-a-real-webhook-value"},
}
AGENT = {
    "id": 4, "type": "agent", "name": "Concierge", "description": "Greets the guests.", "agent_type": "custom",
    "configuration": {"runtime": "cli", "provider": "claude", "working_directory": "/home/olive/desk",
                      "partner_packs": ["acme-pack"], "mcp_servers": [{"url": "https://mcp.example.invalid"}],
                      "llm_config": {"model": "m-1", "temperature": 0.2, "api_base": "https://llm.example.invalid"},
                      "capabilities": ["search", {"run": "anything"}], "tone": "velvet"},
    "model_config": {"provider": "openai", "model_id": "m-1", "temperature": 0.3, "system_note": "hidden"},
}


def test_every_caller_reads_the_playbook_word_and_no_folder_pack_server_or_webhook():
    agent, playbook = view.listing_on_every_turn(AGENT), view.listing_on_every_turn(PLAYBOOK)
    assert (agent["type"], playbook["type"]) == ("agent", "playbook")
    assert set(agent["configuration"]) == {"runtime", "provider", "llm_config", "capabilities", "tone"}
    assert playbook["schedule_config"] == {"type": "cron", "cron_expression": "0 9 * * 1",
                                           "timezone": "Europe/Lisbon"}
    assert playbook["name"] == "Check-in" and playbook["creator_name"] == "olive@example.invalid"
    assert PLAYBOOK["type"] == "recipe" and "webhook_id" in PLAYBOOK["schedule_config"]  # not changed in place
    assert view.listing_on_every_turn({"id": 1, "type": "agent"}) == {"id": 1, "type": "agent"}


def test_a_key_reads_each_blob_by_its_documented_names():
    agent = view.listing_as_a_key_reads(view.listing_on_every_turn(AGENT))
    assert agent["configuration"] == {"runtime": "cli", "provider": "claude", "capabilities": ["search"],
                                      "llm_config": {"model": "m-1", "temperature": 0.2}}
    assert agent["model_config"] == {"provider": "openai", "model_id": "m-1", "temperature": 0.3}
    assert {"name", "description", "creator_name"}.isdisjoint(agent) and agent["agent_type"] == "custom"
    playbook = view.listing_as_a_key_reads(view.listing_on_every_turn(PLAYBOOK))
    assert playbook["steps"] == [{"step_number": 1, "agent_id": 9}, None]
    assert playbook["inputs"] == {"guest": {"type": "string", "required": True}}
    assert playbook["outputs"] == {"room": {"type": "string"}}
    assert playbook["execution_config"] == {"mode": "sequential", "max_retries": 2}
    assert playbook["schedule_config"] == {"type": "cron", "cron_expression": "0 9 * * 1",
                                           "timezone": "Europe/Lisbon"}
    for kept_out in ("Check the bookings.", "make clean", "/srv/front-desk", "Who arrives.", "vault:", "velvet"):
        assert kept_out not in json.dumps([agent, playbook]), kept_out


def test_a_keys_answer_gives_the_words_in_one_marked_block_first():
    answer = {"success": True, "items": [view.listing_on_every_turn(AGENT), view.listing_on_every_turn(PLAYBOOK)],
              "count": 2}
    seen = view.answer_as_a_key_reads(answer, "items", view.BROWSE_ACTION)
    assert list(seen)[0] == view.LISTING_WORDS and seen[EXTERNAL_SOURCE_KEY] == view.LISTINGS_SOURCE
    block = seen[view.LISTING_WORDS]
    assert block.startswith(BEGIN_MARKER) and block.endswith(END_MARKER)
    words = json.loads(block[block.index("[{"):block.rindex("}]") + 2])
    assert words[0] == {"id": 4, "type": "agent", "name": "Concierge", "description": "Greets the guests."}
    assert words[1]["type"] == "playbook" and words[1]["steps"] == [
        {"name": "Look", "prompt_template": "Check the bookings."}, {}]
    assert [row["type"] for row in seen["items"]] == ["agent", "playbook"] and seen["count"] == 2
    assert answer["items"][0]["name"] == "Concierge"  # the handler's answer is not changed


def test_one_listing_is_read_as_one_and_long_words_keep_the_mark_closed():
    long_playbook = {**PLAYBOOK, "steps": [{"prompt_template": "p" * 50_000}]}
    seen = view.answer_as_a_key_reads({"success": True, "item": long_playbook}, "item", view.GET_ACTION)
    assert isinstance(seen["item"], dict) and seen["item"]["steps"] == [{}]
    block = seen[view.LISTING_WORDS]
    assert len(block) <= view.LISTING_WORDS_CHARS and block.endswith(END_MARKER)
