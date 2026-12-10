"""PRD-300 §5.5 (D6, US-109): an action a feed runs must say by its name that it only reads. Pure.

* Names that read pass, including names whose nouns core's send rules list (orders, charges).
* Names with a verb that changes or sends are refused naming that verb, even beside a read word; a name with no read
  word is refused, and ``download`` is not a read word here.
* The two lists are exactly the PRD's.
"""
from __future__ import annotations

import pytest

from services.dashboards.feeds.read_rule import CHANGE_VERBS, READ_WORDS, read_only_problem

NO_READ_WORD = ("{action} does not say that it reads: a feed runs only an action whose name holds one of get, list, "
                "fetch, search, find, retrieve, read, lookup or count.")
CHANGES = "{action} holds the word {word}, so it may change or send something: a feed runs only an action that reads."


@pytest.mark.parametrize("action", [
    "GMAIL_FETCH_EMAILS",
    "SHOPIFY_LIST_ORDERS",
    "SHOPIFY_GET_ORDER",
    "STRIPE_LIST_CHARGES",
    "GITHUB_LIST_COMMITS",
    "GOOGLECALENDAR_EVENTS_LIST",
    "HUBSPOT_SEARCH_CONTACTS",
    "shopify_count_orders",
])
def test_a_name_that_reads_passes(action):
    assert read_only_problem(action) is None


@pytest.mark.parametrize("action, word", [
    ("GMAIL_SEND_EMAIL", "send"),
    ("HUBSPOT_GET_OR_CREATE_CONTACT", "create"),
    ("NOTION_UPDATE_PAGE", "update"),
    ("SLACK_DELETE_MESSAGE", "delete"),
    ("STRIPE_CREATE_REFUND", "create"),
    ("SHOPIFY_LIST_AND_CANCEL_ORDERS", "cancel"),
])
def test_a_name_with_a_verb_that_changes_or_sends_is_refused_naming_it(action, word):
    assert read_only_problem(action) == CHANGES.format(action=action, word=word)


@pytest.mark.parametrize("action", ["GOOGLEDRIVE_DOWNLOAD_FILE", "SLACK_CHANNELS_HISTORY", "LISTENER_PING", ""])
def test_a_name_with_no_read_word_is_refused(action):
    assert read_only_problem(action) == NO_READ_WORD.format(action=action)


def test_the_name_is_read_word_by_word_not_by_its_letters():
    # "setting" and "address" hold "set" and "add" as letters, not as words; "settings" is no verb.
    assert read_only_problem("ACME_GET_SETTINGS") is None
    assert read_only_problem("ACME_LIST_ADDRESSES") is None
    assert read_only_problem("ACME_SET_SETTINGS_LIST") == CHANGES.format(action="ACME_SET_SETTINGS_LIST", word="set")


def test_the_two_lists_are_exactly_the_prds():
    assert READ_WORDS == {"get", "list", "fetch", "search", "find", "retrieve", "read", "lookup", "count"}
    assert CHANGE_VERBS == {"create", "update", "delete", "remove", "replace", "upsert", "send", "insert", "write",
                            "modify", "edit", "patch", "cancel", "archive", "merge", "upload", "invite", "approve",
                            "publish", "purchase", "buy", "pay", "add", "set"}
    assert "download" not in READ_WORDS
