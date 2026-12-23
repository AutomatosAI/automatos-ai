"""#2119: the hourly clean-up deletes nobody's memory because of somebody else's.

#1438 kept same-shaped facts about different subjects. These still went:

* a member's private memory, because of another member's (owner and scope were never read);
* a fact about "Customer Acme", because of the same one about "Customer Globex";
* a rule its owner stated, because of an agent's newer note;
* a correction ("10 kg", "not open"), folded into the older fact as a near-duplicate.

Where the rules cannot tell, both are kept: a stale fact stays rather than a true one going.
"""
from __future__ import annotations

import pytest

from modules.memory.operations.contradiction import plan_consolidation


def _m(id_, text, day, importance=0.5, **metadata):
    return {"id": id_, "memory": text, "importance": importance, "created_at": f"2026-12-{day:02d}",
            "metadata": metadata}


def _deleted(*memories):
    plan = plan_consolidation(list(memories))
    return sorted([gone for merge in plan.merges for gone in merge.merged_from]
                  + [s.loser["id"] for s in plan.supersessions])


def _private(id_, owner, text, day, **more):
    return _m(id_, text, day, scope="private", owner=owner, **more)


SAME = "I prefer short answers in the morning"
FRENCH, GERMAN = "I prefer answers written in French please", "I prefer answers written in German please"


@pytest.mark.parametrize("anns,bobs", [(SAME, SAME), (SAME, SAME + " please"), (FRENCH, GERMAN)])
def test_one_members_private_memory_never_goes_because_of_anothers(anns, bobs):
    assert _deleted(_private("ann", "user:1", anns, 1), _private("bob", "user:2", bobs, 2)) == []


def test_a_private_memory_and_a_shared_one_are_left_alone():
    assert _deleted(_private("ann", "user:1", SAME, 1), _m("shared", SAME, 2, scope="workspace")) == []
    assert _deleted(_m("legacy", SAME, 1), _private("ann", "user:1", SAME, 2)) == []


def test_one_persons_own_private_memories_are_still_tidied():
    assert _deleted(_private("old", "user:1", FRENCH, 1), _private("new", "user:1", GERMAN, 2)) == ["old"]
    assert _deleted(_private("a", "user:1", SAME, 1), _private("b", "user:1", SAME + " please", 2)) == ["a"]


def test_the_workspaces_shared_facts_are_still_tidied_together():
    older = _m("old", "The deploy target is the staging cluster.", 1, scope="workspace", owner="user:1")
    newer = _m("new", "The deploy target is the production cluster.", 2, scope="workspace", owner="user:2")
    legacy = _m("legacy", "The deploy target is the production cluster now.", 1)
    assert _deleted(older, newer, legacy) == ["legacy", "old"]


@pytest.mark.parametrize("older,newer", [
    ("Customer Acme prefers invoices by email", "Customer Globex prefers invoices by email"),
    ("The client Acme wants a weekly report on Monday", "The client Globex wants a weekly report on Monday"),
    ("Our customer Acme prefers invoices by email", "Our customer Globex prefers invoices by email"),
    ("Our biggest customer Acme pays by card", "Our biggest customer Globex pays by card"),
    ("The user's client Acme prefers invoices by email", "The user's client Globex prefers invoices by email"),
    ("The meeting in Leeds starts at 9", "The meeting in York starts at 9"),
    ("The training in Leeds costs 40 pounds", "The training in York costs 40 pounds"),
    ("Customers like Acme pay by card", "Customers like Globex pay by card"),
    ("Customers based in Leeds pay by card", "Customers based in York pay by card"),
    ("Our customer who is in Leeds pays by card", "Our customer who is in York pays by card"),
    ("Customers in Leeds pay by card", "Customers in York pay by card"),
    ("Deliveries on Monday go to Leeds", "Deliveries on Friday go to Leeds"),
    ("The report is sent to our customer Acme by email", "The report is sent to our customer Globex by email"),
    ("The primary contact at Acme is Dana Ruiz", "The primary contact at Globex is Dana Ruiz"),
    ("Send the monthly invoices to Acme on Monday", "Send the monthly invoices to Globex on Monday"),
    ("Invoice 12 was paid by bank transfer in May", "Invoice 14 was paid by bank transfer in May"),
    ("Alice reviews every change that Bob makes to billing", "Bob reviews every change that Alice makes to billing"),
])
def test_the_same_fact_about_two_subjects_is_kept_for_both(older, newer):
    assert _deleted(_m("a", older, 1), _m("b", newer, 2)) == []
    assert _deleted(_m("a", older, 1, importance=0.9), _m("b", newer, 2)) == []


MONDAY, FRIDAY = "Always send the client invoices on Monday", "Always send the client invoices on Friday"
RULE = {"stated_by": "owner", "owner": "user:1"}


@pytest.mark.parametrize("scope", ["private", "workspace"])
@pytest.mark.parametrize("note", [FRIDAY, MONDAY + " please", "Never send the client invoices on Monday"])
def test_a_rule_its_owner_stated_is_never_deleted(scope, note):
    rule = _m("rule", MONDAY, 1, importance=0.1, scope=scope, **RULE)
    assert "rule" not in _deleted(rule, _m("note", note, 2, importance=0.9, scope=scope, owner="user:1"))
    assert "rule" not in _deleted(rule, _m("rule2", note, 2, importance=0.9, scope=scope, **RULE))


def test_an_agents_older_note_still_gives_way_to_the_rule():
    rule = _m("rule", MONDAY, 2, scope="workspace", **RULE)
    assert _deleted(_m("note", FRIDAY, 1, importance=0.9, scope="workspace"), rule) == ["note"]


@pytest.mark.parametrize("older,newer", [
    ("The parcel weight limit is 12 kg", "The parcel weight limit is 10 kg"),
    ("The team's daily stand-up is at 10", "The team's daily stand-up is at 11"),
    ("The free delivery area is the UK", "The free delivery area is the EU"),
    ("The project deadline is on March 1st", "The project deadline is on March 3rd"),
    ("The user prefers Slack over email", "The user prefers Teams over email"),
    ("Acme has 40 employees in Leeds", "Acme has 50 employees in Leeds"),
    ("The sync is scheduled for Monday", "The sync is scheduled for Friday"),
    ("The setup fee is £900", "The setup fee is £1,200"),
    ("The delivery charge is £10", "The delivery charge is £12.50"),
    ("The daily call starts at 9am", "The daily call starts at 9:30am"),
    ("The weekly meeting is on Tuesdays", "The weekly meeting is on Thursdays"),
    ("Acme uses Slack for support", "Acme does not use Slack for support"),
    ("Acme doesn't use Slack for support", "Acme uses Slack for support"),
    ("The office is open on bank holidays", "The office is not open on bank holidays"),
    ("The office is not open on bank holidays", "The office is open on bank holidays"),
    ("The office is open on bank holidays", "The office isn't open on bank holidays"),
    ("The office is open on bank holidays", "The office isn\u2019t open on bank holidays"),
    ("We can ship to Norway on Sundays", "We can't ship to Norway on Sundays"),
    ("We can ship to Norway on Sundays", "We cannot ship to Norway on Sundays"),
    ("Acme is a client of the Leeds office", "Acme is no longer a client of the Leeds office"),
])
@pytest.mark.parametrize("importance", [0.1, 0.5, 0.9])
def test_a_correction_replaces_the_older_fact_however_important_it_was(older, newer, importance):
    assert _deleted(_m("old", older, 1, importance=importance), _m("new", newer, 2)) == ["old"]


@pytest.mark.parametrize("general,narrower", [
    ("The parcel weight limit is 12 kg", "The parcel weight limit is 30 kg for freight customers"),
    ("The cancellation notice period is 30 days",
     "The cancellation notice period is 90 days for customers on multi year contracts"),
    ("The office in Leeds has 4 desks", "The office in Leeds has 9 desks in the upstairs annexe for contractors"),
    ("The office is open on bank holidays", "The office is open on bank holidays except Christmas"),
    ("Acme has an office in Leeds", "Acme has an office in Leeds and York"),
    ("Invoices are due after 30 days", "Invoices are due after 30 days, or 60 for Acme"),
])
@pytest.mark.parametrize("importance", [0.1, 0.9])
def test_a_general_fact_and_a_narrower_one_are_both_kept(general, narrower, importance):
    a, b = _m("a", general, 1, importance=importance), _m("b", narrower, 2)
    assert _deleted(a, b) == []
    assert _deleted({**a, "created_at": "2026-12-03"}, b) == []


@pytest.mark.parametrize("one,other", [
    ("The parcel weight limit is 12 kg", "The parcel weight limit is strictly enforced"),
    ("The minimum order value is 50", "The minimum order value is negotiable"),
    ("The office door code is 42", "The office door code is changed monthly"),
    ("Dana is in HR", "Dana is in Leeds"),
    ("Acme uses AI", "Acme uses Xero"),
    ("The sample weight is 1.5 kg and rising", "The sample weight is 15 kg"),
    ("The Leeds office is open", "The Leeds office is a listed building"),
    ("The new starter Dana needs a laptop", "The new starter Dana needs a parking permit"),
    ("The user's wife is called Sam", "The user's wife is a doctor"),
    ("The sales team is in Leeds", "The sales team is in York and Hull"),
    ("The wholesale flower delivery contact is Priya Ruiz Smith",
     "The wholesale flower delivery contact is Dana or Lena"),
])
def test_two_facts_about_one_thing_are_both_kept(one, other):
    assert _deleted(_m("a", one, 1, importance=0.1), _m("b", other, 2)) == []
    assert _deleted(_m("b", other, 1, importance=0.1), _m("a", one, 2)) == []


def test_an_exception_to_a_rule_is_kept_beside_it():
    rule = _m("rule", MONDAY, 1, scope="workspace", **RULE)
    for importance in (0.1, 0.9):
        assert _deleted(rule, _m("note", MONDAY + " except to Acme", 2, importance, scope="workspace")) == []


def test_a_fold_never_loses_a_word():
    short, longer = "The user likes short answers", "The user likes short polite answers"
    assert _deleted(_m("short", short, 1, 0.9), _m("longer", longer, 2)) == []
    assert _deleted(_m("short", short, 1), _m("longer", longer, 2)) == ["short"]


@pytest.mark.parametrize("text", ["", "   ", "The", "...", "\u4f1a\u8bae\u5728\u5468\u4e00"])
def test_a_text_with_few_words_or_none_is_left_alone(text):
    assert _deleted(_m("a", text, 1), _m("b", "The office is open", 2), _m("c", None, 3)) == []


@pytest.mark.parametrize("fact,other", [
    ("Users who pay can post", "Users who no longer pay can post"),
    ("Customers who are on a plan get support", "Customers who are not on a plan get support"),
    ("Customers on a monthly plan pay by card", "Customers not on a monthly plan pay by card"),
    ("Orders paid by Friday are shipped", "Orders not paid by Friday are shipped"),
    ("When it rains the market opens late", "When it never rains the market opens late"),
])
def test_a_negation_of_which_one_is_not_a_negation_of_the_fact(fact, other):
    assert _deleted(_m("a", fact, 1, importance=0.1), _m("b", other, 2)) == []
    assert _deleted(_m("b", other, 1, importance=0.1), _m("a", fact, 2)) == []


@pytest.mark.parametrize("fact,negated", [
    ("Acme uses Slack for support", "Acme no longer uses Slack for support"),
    ("Acme pays its invoices late", "Acme never pays its invoices late"),
    ("Acme has a parking permit", "Acme has no parking permit"),
])
def test_a_negation_of_the_fact_itself_still_replaces_it(fact, negated):
    assert _deleted(_m("a", fact, 1), _m("b", negated, 2)) == ["a"]


def test_a_negation_that_says_more_than_no_is_kept_beside_the_fact():
    assert _deleted(_m("a", "The office is open on bank holidays", 1, importance=0.9),
                    _m("b", "The office is not open on bank holidays in May", 2)) == []


@pytest.mark.parametrize("again", [
    "As noted, the smoke ventilation contractor for InBuildUK is a U.K. firm.",
    "The smoke-ventilation contractor for InBuildUK is the UK firm!",
])
def test_a_restatement_still_folds_into_one(again):
    assert _deleted(_m("a", "The smoke ventilation contractor for InBuildUK is a UK firm.", 1), _m("b", again, 2)) == ["a"]


def test_a_fact_that_was_replaced_replaces_nothing_itself():
    first = _m("1", "The deploy target is the staging cluster.", 1)
    second = _m("2", "The deploy target is the preview cluster.", 2)
    third = _m("3", "The deploy target is the production cluster.", 3)
    assert _deleted(second, first, third) == ["1", "2"]
