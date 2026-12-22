"""PRD-300 §5.5 (D6, US-109): an action a feed runs must only read, by its name and the provider's marks. Pure.

* The lead's table: each name with no change mark (tags None, [], ["readOnlyHint"] or ["important"]: a name that
  begins with a read word or holds a change verb gets the same answer with each), and each with each of the three
  change marks. A name that does not begin with a read word is refused with no read mark.
* The read mark (14 Dec 2026, the maintainer's decision): a name whose read word is not first is let through with
  the provider's read mark, read without regard to case or spaces, and refused without it; a read mark never
  outweighs a change mark or a change verb in the name; tags that are not a list or tuple of texts hold no mark.
* On the mark's path only, an act word among the action's own words (``ACT_WORDS``, a versioned form included)
  refuses it with its own sentence, and so does a name whose last own word is no read word (``query`` and
  ``report`` count): the mark alone is never enough. A name that begins with a read word is judged as before.
* A report (16 Dec 2026, the maintainer's decision): with the read mark, a name that ends with ``report`` or
  ``reports`` reads, and ``run`` does not refuse it. Nothing else about a report's name is let through.
* The marks on their own: only a list or tuple of texts is read, without regard to case and surrounding spaces.
* The version rule: a change verb with ``v`` and digits written onto it counts as that verb.
* The app's own words are taken off the front once, and only when the name starts with all of them.
* The lists are pinned.

Every name in the table is a real action of that app, except ``OUTLOOK_OUTLOOK_LIST_MESSAGES`` and
``HUBSPOT_GET_OR_CREATE_CONTACT``, which are made up to show a shape.
"""
from __future__ import annotations

import pytest

from services.dashboards.feeds.read_rule import (
    ACT_WORDS, CHANGE_VERBS, MARK_READ_WORDS, NAMED_READS, READ_FORMS, READ_MARK, READ_WORDS, REPORT_ACT_WORDS,
    REPORT_WORDS,
    act_word, change_mark, change_verb, own_words, read_mark, read_only_problem,
)

MARKED = "{action} is marked as an action that {does} something: a feed runs only an action that reads."
CHANGES = "{action} holds the word {word}, so it may change or send something: a feed runs only an action that reads."
MARK_NOT_ENOUGH = ("{action} is marked read-only by the provider, but the mark alone is not enough: a feed runs a marked "
                   "action only when its name, after its app's name, begins with one of get, list, fetch, search, "
                   "find, retrieve, read, lookup or count, or ends with one of them, query or report.")
ACTS = ("{action} holds the word {word}, so it may do something: the provider's read-only mark alone lets through only "
        "a name with no such word.")
NO_READ_WORD = ("{action} does not begin with a word that says it reads, and the provider does not mark it as "
                "read-only either: a feed runs only an action whose name, after its app's name, begins with one of "
                "get, list, fetch, search, find, retrieve, read, lookup or count, or one the provider marks as "
                "read-only whose name ends with one of them, query or report.")

NO_CHANGE_MARK = [None, [], ["readOnlyHint"], ["important"]]
NO_READ_MARK = [None, [], ["important"], ["idempotentHint"]]
READ_MARKS = [["readOnlyHint"], ["READONLYHINT"], [" readOnlyHint "], ("readOnlyHint",), ["important", "readonlyhint"],
              [7, "readOnlyHint"]]
NOT_TAGS = ["readOnlyHint", {"readOnlyHint": True}, 7, [1, None, {"readOnlyHint": True}]]
# Made up: reads whose read word is not first, of the shapes a calendar app's catalogue holds.
READ_WORD_LATER = [("ACME_EVENTS_LIST", "ACME"), ("ACME_EVENTS_GET", "ACME"), ("ACME_FREE_BUSY_QUERY", "ACME"),
                   ("ACME_CALENDAR_LIST_LIST", "ACME")]
CHANGE_MARK = [(["createHint"], "creates"), (["updateHint"], "changes"), (["destructiveHint"], "deletes")]

READS = [
    ("GMAIL_FETCH_EMAILS", "GMAIL"),
    ("SHOPIFY_LIST_ORDERS", "SHOPIFY"),
    ("STRIPE_LIST_CHARGES", "STRIPE"),
    ("GOOGLE_ANALYTICS_LIST_ACCOUNTS", "GOOGLE_ANALYTICS"),
    ("SHOPIFY_RETRIEVES_A_LIST_OF_PRODUCTS", "SHOPIFY"),
    ("LIST_ORDERS", "SHOPIFY"),  # the name does not start with its app, so nothing is taken off
]
DOES_NOT_BEGIN = [
    ("GMAIL_SETTINGS_GET_IMAP", "GMAIL"),
    ("GITHUB_ACTIONS_GET_HOSTED_RUNNER_FOR_ORG", "GITHUB"),
    ("HUBSPOT_BATCH_READ_WORKFLOWS", "HUBSPOT"),
    ("STRIPE_POST_V1_SUBSCRIPTIONS_LIST_SUBSCRIPTIONS", "STRIPE"),
    ("OUTLOOK_OUTLOOK_LIST_MESSAGES", "OUTLOOK"),  # after one outlook comes another
    ("GOOGLEDRIVE_DOWNLOAD_FILE", "GOOGLEDRIVE"),
]
CHANGE_VERB_IN_NAME = [
    ("GITHUB_MARK_NOTIFICATIONS_AS_READ", "GITHUB", "mark"),
    ("TRELLO_MOVE_ALL_LIST_CARDS", "TRELLO", "move"),
    ("HUBSPOT_RENAME_CRM_LIST", "HUBSPOT", "rename"),
    ("STRIPE_DELETEV1_SUBSCRIPTIONS_LIST_SUBSCRIPTIONS", "STRIPE", "delete"),
    ("HUBSPOT_GET_OR_CREATE_CONTACT", "HUBSPOT", "create"),
    ("GITLAB_LIST_MERGE_REQUESTS", "GITLAB", "merge"),  # a known wrong refusal: a merge request is a thing
    ("SLACK_SEND_MESSAGE", "SLACK", "send"),
]
EVERY_ROW = READS + DOES_NOT_BEGIN + [(action, app) for action, app, _ in CHANGE_VERB_IN_NAME]


# --------------------------------------------------------------------------- the table, with no change mark


@pytest.mark.parametrize("tags", NO_CHANGE_MARK)
@pytest.mark.parametrize("action, app", READS)
def test_a_name_that_begins_with_a_read_word_reads_whatever_tag_that_is_not_a_change_mark_it_has(action, app, tags):
    assert read_only_problem(action, app, tags) is None


@pytest.mark.parametrize("tags", NO_READ_MARK)
@pytest.mark.parametrize("action, app", DOES_NOT_BEGIN + READ_WORD_LATER)
def test_a_name_that_does_not_begin_with_a_read_word_is_refused_without_the_read_mark(action, app, tags):
    assert read_only_problem(action, app, tags) == NO_READ_WORD.format(action=action)


@pytest.mark.parametrize("tags", NO_CHANGE_MARK)
@pytest.mark.parametrize("action, app, word", CHANGE_VERB_IN_NAME)
def test_a_name_with_a_change_verb_is_refused_naming_it(action, app, word, tags):
    assert read_only_problem(action, app, tags) == CHANGES.format(action=action, word=word)


# --------------------------------------------------------------------------- the table, with a change mark


@pytest.mark.parametrize("tags, does", CHANGE_MARK)
@pytest.mark.parametrize("action, app", EVERY_ROW)
def test_every_row_with_a_change_mark_is_refused_by_the_mark(action, app, tags, does):
    assert read_only_problem(action, app, tags) == MARKED.format(action=action, does=does)


# --------------------------------------------------------------------------- the read mark (14 Dec 2026)


@pytest.mark.parametrize("tags", READ_MARKS)
@pytest.mark.parametrize("action, app", READ_WORD_LATER)
def test_a_name_whose_read_word_is_not_first_reads_with_the_providers_read_mark(action, app, tags):
    assert read_mark(tags) is True
    assert read_only_problem(action, app, tags) is None


@pytest.mark.parametrize("tags", NOT_TAGS)
@pytest.mark.parametrize("action, app", READ_WORD_LATER)
def test_tags_that_are_not_a_list_of_texts_hold_no_read_mark(action, app, tags):
    assert read_mark(tags) is False
    assert read_only_problem(action, app, tags) == NO_READ_WORD.format(action=action)


@pytest.mark.parametrize("tags, does", CHANGE_MARK)
@pytest.mark.parametrize("action, app", READ_WORD_LATER)
def test_a_read_mark_beside_a_change_mark_is_refused_by_the_change_mark(action, app, tags, does):
    assert read_only_problem(action, app, ["readOnlyHint", *tags]) == MARKED.format(action=action, does=does)


@pytest.mark.parametrize("action, word", [
    ("ACME_EVENTS_UPDATE", "update"), ("ACME_EVENTS_LIST_AND_DELETE", "delete"), ("ACME_CALENDAR_SENDV2", "send"),
    ("ACME_EVENTS_MARK_SEEN", "mark"),
])
def test_a_read_mark_never_lets_through_a_name_with_a_change_verb(action, word):
    assert read_only_problem(action, "ACME", ["readOnlyHint"]) == CHANGES.format(action=action, word=word)


@pytest.mark.parametrize("tags", NO_READ_MARK + READ_MARKS)
def test_a_name_that_begins_with_a_read_word_reads_as_before_with_or_without_the_read_mark(tags):
    assert read_only_problem("ACME_LIST_EVENTS", "ACME", tags) is None
    assert read_only_problem("ACME_FIND_EVENT", "ACME", tags) is None


@pytest.mark.parametrize("action", ["ACME_ORDERS_LIST", "ACME_FREE_BUSY_QUERY"])
def test_a_marked_name_with_no_act_word_is_let_through(action):
    assert read_only_problem(action, "ACME", ["readOnlyHint"]) is None


@pytest.mark.parametrize("action, word", [
    ("ACME_REPORT_EXPORT", "export"), ("ACME_JOB_RUN", "run"), ("ACME_EVENTS_SYNC", "sync"),
    ("ACME_WEBHOOK_TESTV2", "test"),
])
def test_a_marked_name_with_an_act_word_is_refused_naming_it(action, word):
    assert act_word(word) == word
    assert read_only_problem(action, "ACME", ["readOnlyHint"]) == ACTS.format(action=action, word=word)


@pytest.mark.parametrize("tags", NO_READ_MARK + READ_MARKS)
@pytest.mark.parametrize("action", ["ACME_LIST_POSTS", "ACME_GET_RUN", "ACME_LIST_SHARES", "ACME_FIND_TEST_RUNS"])
def test_an_act_word_never_refuses_a_name_that_begins_with_a_read_word(action, tags):
    assert read_only_problem(action, "ACME", tags) is None


def test_an_act_word_in_the_apps_own_words_does_not_refuse():
    assert read_only_problem("SYNC_ORDERS_QUERY", "SYNC", ["readOnlyHint"]) is None


def test_without_the_read_mark_an_act_word_name_keeps_the_old_sentence():
    assert read_only_problem("ACME_REPORT_EXPORT", "ACME", None) == NO_READ_WORD.format(action="ACME_REPORT_EXPORT")


@pytest.mark.parametrize("action", ["ACME_ORDERS_LIST", "ACME_ORDER_GET", "ACME_FREE_BUSY_QUERY", "ACME_ORDER_LIST_GET"])
def test_a_marked_name_that_ends_with_a_read_word_is_let_through(action):
    assert read_only_problem(action, "ACME", ["readOnlyHint"]) is None


@pytest.mark.parametrize("action", [
    "ACME_DELETEUSER",            # a change verb glued to a thing: on no list
    "ACME_USER_DELETE1",          # a digit, not a version: on no list
    "ACME_ORDER_FULFILL",         # a verb on neither list
    "ACME_ORDERS_LIST_ALL",       # a read word, but not last
    "ACME_USERS_LIST_DELETEALL",
])
def test_a_marked_name_that_does_not_end_with_a_read_word_is_refused(action):
    assert read_only_problem(action, "ACME", ["readOnlyHint"]) == MARK_NOT_ENOUGH.format(action=action)


def test_an_act_word_refuses_a_marked_name_that_ends_with_a_read_word():
    assert read_only_problem("ACME_EXPORT_LIST", "ACME", ["readOnlyHint"]) == ACTS.format(action="ACME_EXPORT_LIST",
                                                                                          word="export")


def test_without_the_mark_a_name_that_ends_with_a_read_word_keeps_the_old_sentence():
    assert read_only_problem("ACME_ORDERS_LIST", "ACME", None) == NO_READ_WORD.format(action="ACME_ORDERS_LIST")


def test_a_change_mark_beside_a_read_mark_still_refuses():
    assert read_only_problem("SHOPIFY_LIST_ORDERS", "SHOPIFY", ["readOnlyHint", "destructiveHint"]) == (
        MARKED.format(action="SHOPIFY_LIST_ORDERS", does="deletes"))


# --------------------------------------------------------------------------- reports (16 Dec 2026)

REPORTS = ["ACME_RUN_REPORT", "ACME_BATCH_RUN_REPORTS", "ACME_RUN_PIVOT_REPORT", "ACME_RUN_REALTIME_REPORT",
           "ACME_SALES_REPORT"]


@pytest.mark.parametrize("tags", READ_MARKS)
@pytest.mark.parametrize("action", REPORTS)
def test_a_report_the_provider_marks_read_only_is_a_read(action, tags):
    assert read_only_problem(action, "ACME", tags) is None


@pytest.mark.parametrize("tags", NO_READ_MARK)
@pytest.mark.parametrize("action", REPORTS)
def test_a_report_without_the_read_mark_is_refused(action, tags):
    assert read_only_problem(action, "ACME", tags) == NO_READ_WORD.format(action=action)


@pytest.mark.parametrize("tags, does", CHANGE_MARK)
@pytest.mark.parametrize("action", REPORTS)
def test_a_report_marked_as_a_change_is_refused_even_beside_the_read_mark(action, tags, does):
    assert read_only_problem(action, "ACME", ["readOnlyHint", *tags]) == MARKED.format(action=action, does=does)


@pytest.mark.parametrize("action, word", [
    ("ACME_GENERATE_REPORT", "generate"), ("ACME_EXPORT_REPORT", "export"), ("ACME_DOWNLOAD_REPORT", "download"),
    ("ACME_EMAIL_REPORT", "email"), ("ACME_SAVE_REPORT", "save"), ("ACME_REQUEST_REPORT", "request"),
    ("ACME_QUEUE2_REPORT", "queue"), ("ACME_DELETE1_REPORT", "delete"), ("ACME_EXPORT2_REPORT", "export"),
    ("ACME_SCHEDULE_RUN_REPORT", "schedule"), ("ACME_RUN_AND_SHARE_REPORT", "share"),
])
def test_a_report_that_does_more_than_run_is_refused_naming_the_word(action, word):
    assert read_only_problem(action, "ACME", ["readOnlyHint"]) == ACTS.format(action=action, word=word)


@pytest.mark.parametrize("action, word", [("ACME_CREATE_REPORT", "create"), ("ACME_RUN_UPDATE_REPORT", "update")])
def test_a_report_with_a_change_verb_is_refused(action, word):
    assert read_only_problem(action, "ACME", ["readOnlyHint"]) == CHANGES.format(action=action, word=word)


@pytest.mark.parametrize("action", ["ACME_RUN_REPORT_TASK", "ACME_REPORT_RUN", "ACME_RUN_WORKFLOW", "ACME_RUN_QUERY"])
def test_run_is_let_through_only_in_a_name_that_ends_with_a_report(action):
    assert read_only_problem(action, "ACME", ["readOnlyHint"]) == ACTS.format(action=action, word="run")


# --------------------------------------------------------------------------- the marks on their own


@pytest.mark.parametrize("tags, does", [
    (["readOnlyHint", "destructiveHint"], "deletes"),
    (["DESTRUCTIVEHINT"], "deletes"),
    ([" updateHint "], "changes"),
    (["createHint", "updateHint"], "changes"),
    (["createHint", "updateHint", "destructiveHint"], "deletes"),
    (("createHint",), "creates"),
])
def test_a_change_mark_says_what_the_action_does(tags, does):
    assert change_mark(tags) == does


@pytest.mark.parametrize("tags", [
    "destructiveHint", None, [], ["important"], ["idempotentHint"], ["readOnlyHint"], [1, None, {"a": 1}],
    {"destructiveHint": True}, 7,
])
def test_anything_else_holds_no_change_mark(tags):
    assert change_mark(tags) is None


# --------------------------------------------------------------------------- the version rule and the app's words


@pytest.mark.parametrize("word, verb", [
    ("deletev1", "delete"), ("updatev2", "update"), ("delete", "delete"), ("movev10", "move"),
    ("setv", None), ("addv1x", None), ("listv2", None), ("v1", None), ("settings", None),
])
def test_a_change_verb_with_a_version_counts_as_the_verb(word, verb):
    assert change_verb(word) == verb


def test_a_word_that_only_looks_like_a_versioned_verb_does_not_refuse():
    assert read_only_problem("ACME_LIST_SETV_ITEMS", "ACME", None) is None
    assert read_only_problem("ACME_LIST_ADDV1X", "ACME", None) is None
    assert read_only_problem("ACME_LIST_UPDATEV2", "ACME", None) == CHANGES.format(action="ACME_LIST_UPDATEV2",
                                                                                   word="update")


def test_the_name_is_read_word_by_word_not_by_its_letters():
    # "setting" and "address" hold "set" and "add" as letters, not as words; "settings" is no verb.
    assert read_only_problem("ACME_GET_SETTINGS", "ACME", None) is None
    assert read_only_problem("ACME_LIST_ADDRESSES", "ACME", None) is None
    assert read_only_problem("ACME_SET_SETTINGS_LIST", "ACME", None) == CHANGES.format(
        action="ACME_SET_SETTINGS_LIST", word="set")


@pytest.mark.parametrize("action, app, words", [
    ("GOOGLE_ANALYTICS_LIST_ACCOUNTS", "GOOGLE_ANALYTICS", ("list", "accounts")),
    ("GOOGLE_ANALYTICS_LIST_ACCOUNTS", "google_analytics", ("list", "accounts")),
    ("OUTLOOK_OUTLOOK_LIST_MESSAGES", "OUTLOOK", ("outlook", "list", "messages")),
    ("LIST_ORDERS", "SHOPIFY", ("list", "orders")),
    ("GOOGLE_LIST_FILES", "GOOGLE_ANALYTICS", ("google", "list", "files")),
    ("SHOPIFY_LIST_ORDERS", "", ("shopify", "list", "orders")),
    ("GMAIL", "GMAIL", ()),
])
def test_the_apps_own_words_are_taken_off_once_and_only_when_all_are_there(action, app, words):
    assert own_words(action, app) == words


@pytest.mark.parametrize("action", ["GMAIL", "", "LISTENER_PING", "SLACK_CHANNELS_HISTORY"])
def test_a_name_with_nothing_of_its_own_or_no_read_word_first_is_refused(action):
    assert read_only_problem(action, "GMAIL", None) == NO_READ_WORD.format(action=action)


def test_a_lower_case_name_is_judged_and_named_in_upper_case():
    assert read_only_problem("shopify_count_orders", "SHOPIFY", None) is None
    assert read_only_problem("shopify_delete_order", "SHOPIFY", None) == CHANGES.format(
        action="SHOPIFY_DELETE_ORDER", word="delete")


# --------------------------------------------------------------------------- named reads (22 Dec 2026)


@pytest.mark.parametrize("tags", [None, [], ["readOnlyHint"]])
def test_the_x_profile_lookup_reads_by_its_name_with_or_without_the_read_mark(tags):
    assert read_only_problem("TWITTER_USER_LOOKUP_ME", "TWITTER", tags) is None
    assert read_only_problem("twitter_user_lookup_me", "TWITTER", tags) is None


def test_a_named_read_is_still_refused_by_a_change_mark():
    assert read_only_problem("TWITTER_USER_LOOKUP_ME", "TWITTER", ["createHint"]) == MARKED.format(
        action="TWITTER_USER_LOOKUP_ME", does="creates")


def test_a_name_beside_a_named_read_is_judged_as_before():
    assert read_only_problem("TWITTER_USER_LOOKUP_ME_AND_FOLLOW", "TWITTER", ["readOnlyHint"]) == ACTS.format(
        action="TWITTER_USER_LOOKUP_ME_AND_FOLLOW", word="follow")
    assert read_only_problem("TWITTER_USER_LOOKUP_YOU", "TWITTER", None) == NO_READ_WORD.format(
        action="TWITTER_USER_LOOKUP_YOU")


# --------------------------------------------------------------------------- the lists


def test_the_lists_are_pinned():
    assert READ_WORDS == {"get", "list", "fetch", "search", "find", "retrieve", "read", "lookup", "count"}
    assert READ_FORMS == {"gets", "lists", "fetches", "searches", "finds", "retrieves", "reads", "counts"}
    assert CHANGE_VERBS == {"create", "update", "delete", "remove", "replace", "upsert", "send", "insert", "write",
                            "modify", "edit", "patch", "cancel", "archive", "merge", "upload", "invite", "approve",
                            "publish", "purchase", "buy", "pay", "add", "set", "mark", "move", "rename"}
    assert "download" not in READ_WORDS | READ_FORMS
    assert READ_MARK == "readonlyhint"
    assert {"execute", "run", "export", "sync", "test", "download", "generate", "process"} <= ACT_WORDS
    assert ACT_WORDS.isdisjoint(CHANGE_VERBS) and ACT_WORDS.isdisjoint(READ_WORDS | READ_FORMS)
    assert MARK_READ_WORDS == {"query", "report", "reports"}
    assert REPORT_WORDS == {"report", "reports"} and REPORT_ACT_WORDS == {"run"}
    assert NAMED_READS == {"TWITTER_USER_LOOKUP_ME"}
