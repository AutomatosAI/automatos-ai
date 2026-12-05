"""PRD-294 Wave 1 (US-112, §4.3): a prompt version is checked when it is saved and when it is made live.

* A version that drops a declared name is refused with "This version drops {name}. It cannot be made live.";
  one that adds a name the contract does not know with "This version adds {name}, which the code does not
  fill in."; braces that are not a plain ``{identifier}`` (a JSON example, ``{{``) are never refused.
* A text longer than ``PROMPT_TEXT_MAX_CHARS`` (four times the longest default the code sends) is refused, and
  so is a blank one (empty once stripped), on save and on Make live, for a prompt that declares no names too.
* Save refuses with 422 and stores nothing; Make live runs the same check on a draft saved before, and the
  version live before stays live.
* The routes answer each prompt's declared names, for the screen's chips, and the length limit.

The pure check, then the routes on Postgres (``tests/helpers_prd294_prompts.py``).
"""
from __future__ import annotations

import pytest

from core.services import prompt_check
from core.services.prompt_check import PROMPT_TEXT_MAX_CHARS, refusal_for
from core.services.prompt_contracts import CONTRACTS, get_contract
from tests.helpers_prd294_prompts import (  # noqa: F401 - fixtures used by name
    BASE, REASON, SLUG, api, db_session, filled, settle, stored_prompt, version_id, versions,
)

JSON_EXAMPLE = '\nAnswer as {"agent_id": 1, "names": ["{not a name}"]} and keep {{ this }} too.'


# --------------------------------------------------------------------------- the check


def test_a_text_with_exactly_the_declared_names_fits_whatever_else_it_holds():
    assert refusal_for(SLUG, filled()) is None
    assert refusal_for(SLUG, filled(extra=JSON_EXAMPLE)) is None
    assert refusal_for("auto-tools", 'Call tools as {"tool": "x"}; {{ stays }}.') is None  # declares none


def test_a_dropped_name_is_refused_naming_it():
    text = filled().replace("{agent_name}", "the agent")
    assert refusal_for(SLUG, text) == "This version drops {agent_name}. It cannot be made live."


def test_an_unknown_name_is_refused_naming_it():
    assert refusal_for(SLUG, filled(extra=" {foo}")) == "This version adds {foo}, which the code does not fill in."


def test_both_refusals_name_every_token():
    text = filled(extra=" {zed} {foo}").replace("{persona_block}", "").replace("{agent_type}", "")
    assert refusal_for(SLUG, text) == (
        "This version drops {agent_type}, {persona_block}. It cannot be made live. "
        "This version adds {foo}, {zed}, which the code does not fill in."
    )


def test_the_length_limit_is_four_times_the_longest_default():
    longest = max(len(contract.default) for contract in CONTRACTS.values())
    assert PROMPT_TEXT_MAX_CHARS == prompt_check.PROMPT_TEXT_HEADROOM * longest == 4 * longest
    at_limit = filled() + "x" * (PROMPT_TEXT_MAX_CHARS - len(filled()))
    assert refusal_for(SLUG, at_limit) is None
    refused = refusal_for(SLUG, at_limit + "x")
    assert refused is not None and f"{PROMPT_TEXT_MAX_CHARS:,}" in refused


def test_every_default_fits_its_own_contract():
    for slug, contract in CONTRACTS.items():
        assert refusal_for(slug, contract.default) is None, slug


# --------------------------------------------------------------------------- the routes


def _save(api, prompt_id, content):  # noqa: F811
    return api.client.post(f"{BASE}/{prompt_id}/versions", json={"content": content, "change_note": "try"})


def test_save_refuses_a_dropped_name_and_stores_nothing(api):  # noqa: F811
    prompt = stored_prompt(api.db)
    settle(api.db)
    resp = _save(api, prompt.id, filled().replace("{workspace_name}", "here"))
    assert resp.status_code == 422
    assert resp.json()["detail"] == "This version drops {workspace_name}. It cannot be made live."
    assert versions(api.db, prompt.id) == [(1, "active")]


def test_save_refuses_an_unknown_name_and_stores_nothing(api):  # noqa: F811
    prompt = stored_prompt(api.db)
    settle(api.db)
    resp = _save(api, prompt.id, filled(extra=" {foo}"))
    assert (resp.status_code, resp.json()["detail"]) == (422, "This version adds {foo}, which the code does not fill in.")
    assert versions(api.db, prompt.id) == [(1, "active")]


def test_save_keeps_json_braces_as_written_and_makes_a_draft(api):  # noqa: F811
    prompt = stored_prompt(api.db)
    settle(api.db)
    resp = _save(api, prompt.id, filled(extra=JSON_EXAMPLE))
    assert resp.status_code == 201, resp.text
    assert resp.json()["content"] == filled(extra=JSON_EXAMPLE) and resp.json()["status"] == "draft"
    assert versions(api.db, prompt.id) == [(1, "active"), (2, "draft")]


def test_save_refuses_a_text_over_the_limit(api):  # noqa: F811
    prompt = stored_prompt(api.db)
    settle(api.db)
    resp = _save(api, prompt.id, filled() + "x" * PROMPT_TEXT_MAX_CHARS)
    assert resp.status_code == 422 and f"{PROMPT_TEXT_MAX_CHARS:,}" in resp.json()["detail"]
    assert versions(api.db, prompt.id) == [(1, "active")]


@pytest.mark.parametrize("draft, message", [
    (filled().replace("{agent_name}", "you"), "This version drops {agent_name}. It cannot be made live."),
    (filled(extra=" {task}"), "This version adds {task}, which the code does not fill in."),
])
def test_make_live_runs_the_same_check_on_a_draft_saved_before(api, draft, message):  # noqa: F811
    prompt = stored_prompt(api.db, versions=[(filled(), "active"), (draft, "draft")])
    settle(api.db)
    resp = api.client.post(f"{BASE}/{prompt.id}/versions/{version_id(api.db, prompt.id, 2)}/activate",
                           json={"reason": REASON})
    assert (resp.status_code, resp.json()["detail"]) == (422, message)
    assert versions(api.db, prompt.id) == [(1, "active"), (2, "draft")]


def test_make_live_refuses_a_draft_over_the_limit(api):  # noqa: F811
    prompt = stored_prompt(api.db, versions=[(filled(), "active"), (filled() + "x" * PROMPT_TEXT_MAX_CHARS, "draft")])
    settle(api.db)
    resp = api.client.post(f"{BASE}/{prompt.id}/versions/{version_id(api.db, prompt.id, 2)}/activate",
                           json={"reason": REASON})
    assert resp.status_code == 422
    assert versions(api.db, prompt.id) == [(1, "active"), (2, "draft")]


def test_the_routes_answer_the_declared_names_and_the_limit(api):  # noqa: F811
    prompt = stored_prompt(api.db)
    settle(api.db)
    one = api.client.get(f"{BASE}/{prompt.id}").json()
    assert one["placeholders"] == sorted(get_contract(SLUG).placeholders)
    assert one["max_chars"] == PROMPT_TEXT_MAX_CHARS
    listed = [item for item in api.client.get(BASE).json() if item["slug"] == SLUG]
    assert [item["placeholders"] for item in listed] == [sorted(get_contract(SLUG).placeholders)]


# --------------------------------------------------------------------------- a blank text

NO_NAMES = "auto-tools"  # declares no names, so only the blank check refuses a blank text
BLANKS = ["", " ", "\n\t  \n"]


@pytest.mark.parametrize("blank", BLANKS)
def test_a_blank_text_is_refused_with_one_sentence_even_where_no_names_are_declared(blank):
    assert not get_contract(NO_NAMES).placeholders
    assert refusal_for(NO_NAMES, blank) == prompt_check.BLANK_TEXT
    assert refusal_for(SLUG, blank) == prompt_check.BLANK_TEXT


def test_save_refuses_a_blank_text_and_stores_nothing(api):  # noqa: F811
    prompt = stored_prompt(api.db, slug=NO_NAMES)
    settle(api.db)
    resp = _save(api, prompt.id, " \n ")
    assert (resp.status_code, resp.json()["detail"]) == (422, prompt_check.BLANK_TEXT)
    assert versions(api.db, prompt.id) == [(1, "active")]


def test_make_live_refuses_a_blank_draft_saved_before_and_the_live_version_stays(api):  # noqa: F811
    prompt = stored_prompt(api.db, slug=NO_NAMES,
                           versions=[(get_contract(NO_NAMES).default, "active"), ("  \n", "draft")])
    settle(api.db)
    resp = api.client.post(f"{BASE}/{prompt.id}/versions/{version_id(api.db, prompt.id, 2)}/activate",
                           json={"reason": REASON})
    assert (resp.status_code, resp.json()["detail"]) == (422, prompt_check.BLANK_TEXT)
    assert versions(api.db, prompt.id) == [(1, "active"), (2, "draft")]
