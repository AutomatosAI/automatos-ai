"""What is sensitive without anybody having to say so, what the page says it looked for, and where the next thing is done."""
from __future__ import annotations

from dataclasses import replace

import pytest

from config import config
from services.pdlc import plain_checks, plain_words as words
from services.pdlc.risk import TIER_ROUTINE, TIER_SENSITIVE, TIER_STANDARD, DiffFile, evaluate_risk
from services.pdlc.sensitive_areas import LABELS, PAYMENTS, PERSONAL, SIGN_IN, areas_of
from services.workflow_engine.checks import CATALOGUE
from tests.helpers_pdlc_words import COMMIT, GitHub, Place, bell, db_session, done, tests_said as suite
from tests.test_pdlc_plain_words import GOOD, MAY

FIXTURES = (bell, db_session)  # Used here by name.
HOME, CHANGES = "/api/v1/pdlc/home", "/api/v1/pdlc/changes"
READ = "GITHUB_GET_A_PULL_REQUEST"


@pytest.fixture(autouse=True)
def _local(bell, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")


@pytest.fixture()
def place(db_session):
    return Place(db_session)


@pytest.fixture()
def github(monkeypatch):
    return GitHub(monkeypatch)


def _words(place, run, who="admin", latest=True):
    answer = place.client(who).get(f"{CHANGES}/{run.id}?check_latest={str(latest).lower()}")
    assert answer.status_code == 200, answer.text
    return answer.json()["in_words"]


def _approved(place, **fields):
    run = place.check(**fields)
    run.record = {**run.record, "steps": {**run.record["steps"], "approve-standard-separate": {"state": "done"}, "github-check": {"state": "done"}}}
    place.db.flush()
    return run


# --- which files ---------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize(("path", "areas"), [
    ("src/checkout/payment.py", (PAYMENTS,)), ("src/PayPalButton.tsx", (PAYMENTS,)), ("lib/creditCard.js", (PAYMENTS,)), ("api/bank-account.ts", (PAYMENTS,)),
    ("app/services/invoice_mailer.rb", (PAYMENTS,)), ("src/login/session.ts", (SIGN_IN,)), ("src/SignInForm.tsx", (SIGN_IN,)),
    ("lib/OAuth2Client.ts", (SIGN_IN,)), ("lib/2fa.ts", (SIGN_IN,)), ("pkg/apiKey.go", (SIGN_IN,)), ("config/credentials.yml", (SIGN_IN,)),
    ("src/address/form.tsx", (PERSONAL,)), ("models/user.py", (PERSONAL,)), ("src/users/list.ts", (PERSONAL,)), ("user.service.ts", (PERSONAL,)),
    ("Customers/Export.cs", (PERSONAL,)), ("auth/profile.py", (SIGN_IN, PERSONAL)),
])
def test_a_file_is_sensitive_by_its_own_name_or_its_folders(path, areas):
    assert areas_of(path) == areas
    risk = evaluate_risk([DiffFile(path)], check_outcome="passed")
    assert risk.tier == TIER_SENSITIVE and [one for one in risk.reasons if path in one] == list(risk.reasons)
    assert len(risk.reasons) == len(areas)


@pytest.mark.parametrize("path", [
    "src/author.py", "authors/list.py", "apps/customer-portal/src/index.ts", "src/UserMenu.tsx", "src/profiler.py", "design/tokens.ts",
    "src/signal/in.ts", "src/designer.ts", "src/accountant.ts", "src/checkouts.css", "src/card.tsx", "src/keys/shortcut.ts",
])
def test_a_name_that_only_looks_like_one_is_not(path):
    assert areas_of(path) == ()
    assert evaluate_risk([DiffFile(path)]).tier == TIER_STANDARD


@pytest.mark.parametrize("path", ["docs/login.md", "src/login/login.css", "public/checkout.svg"])
def test_how_it_looks_and_what_is_written_about_it_is_not_sensitive(path):
    assert areas_of(path) == ()


def test_documentation_about_signing_in_is_still_routine():
    assert evaluate_risk([DiffFile("docs/login.md")], check_outcome="passed").tier == TIER_ROUTINE


def test_a_file_that_is_moved_away_is_found_by_its_old_name():
    risk = evaluate_risk([DiffFile("docs/notes.md", previous_filename="src/login.py", status="renamed")], check_outcome="passed")
    assert risk.tier == TIER_SENSITIVE and "src/login.py" in risk.reasons[0]


def test_a_workspaces_own_list_adds_to_these_and_can_not_take_away():
    mine = evaluate_risk([DiffFile("src/login.py"), DiffFile("src/maps/a.py")], app_sensitive_paths=("src/maps",))
    assert len(mine.reasons) == 2 and evaluate_risk([DiffFile("src/login.py")], app_sensitive_paths=("src/maps",)).is_sensitive


# --- what the page says about it -------------------------------------------------------------------------------------------------

def _risk_item(facts):
    return next(one for one in plain_checks.checked(facts) if one["key"] == "risk")


def test_nothing_sensitive_says_what_was_looked_for_and_how():
    item = _risk_item(replace(GOOD, looked_for=LABELS))
    assert item["text"] == "We found nothing sensitive in it."
    assert item["items"][0] == ("Going by the names of its files, we looked for payments, sign-in, personal data, its own tests, how it is built "
                                "and the rules that your team works by.")
    assert "app's settings" in item["items"][1]


def test_a_check_from_before_does_not_claim_to_have_looked():
    [said] = _risk_item(replace(GOOD, looked_for=()))["items"]
    assert "We did not look for payments, sign-in or personal data" in said


@pytest.mark.parametrize(("path", "says"), [("a/payment.py", "Payments"), ("a/login.py", "How people sign in"), ("a/address.py", "Personal data")])
def test_each_area_has_its_words(path, says):
    found = evaluate_risk([DiffFile(path)]).reasons
    [line] = _risk_item(replace(GOOD, sensitive=True, needs=2, risks=found))["items"]
    assert line.startswith(says) and "going by the names of its files" in line


def test_what_was_looked_for_is_kept_with_the_run(place, github):
    assert CATALOGUE["app.risk"].spec.gives["looked_for"] == "text"
    run = place.check(waits=True)
    steps = {**run.record["steps"], "risk": done({**run.record["steps"]["risk"]["answer"], "looked_for": "\n".join(LABELS)})}
    before = _words(place, run)
    run.record = {**run.record, "steps": steps}
    place.db.flush()
    lines = [next(one for one in said["checked"] if one["key"] == "risk")["items"][0] for said in (before, _words(place, run))]
    assert "did not look for payments" in lines[0] and "we looked for payments" in lines[1]


# --- ready to approve, and no more than that -------------------------------------------------------------------------------------

def test_a_change_that_nobody_can_approve_now_is_not_called_ready_to_approve():
    assert words.say(GOOD, MAY).headline == "Ready to approve"
    over = words.say(replace(GOOD, state="finished", stage=words.OVER), MAY)
    assert (over.verdict, over.headline) == ("safe", "It passed our checks")


# --- where the next thing is done -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize(("tests", "who"), [
    (suite("no tests found"), "admin"), (suite("passed (uncounted)"), "editor"),
    (suite("could not check", log="App has no check_command configured."), "admin"), (suite("could not check", log="Setup command failed (exit 1)."), "admin"),
    # A new check may pass, so that comes first.
    (suite("could not check", log="App check timed out."), None), (suite("could not check", log="boom"), None),
    (suite("failed", failed=("tests.test_login::test_sign_in",)), None), (suite(), None),
])
def test_what_is_put_right_in_the_settings_links_to_them(place, github, tests, who):
    found = _words(place, place.check(tests))["settings"]
    assert found == (None if who is None else {"href": f"/pdlc/apps/{place.app.id}?settings=tests", "label": "Open the app's settings", "who": who})


def test_an_app_that_is_gone_has_no_settings_to_open(place, github):
    run = place.check(suite("no tests found"))
    place.db.delete(place.app)
    place.db.flush()
    assert _words(place, run)["settings"] is None


@pytest.mark.parametrize(("main", "who"), [
    ({"outcome": "no tests found"}, "admin"), ({"outcome": "passed (uncounted)"}, "editor"), ({"outcome": "could not check", "why": "Setup command failed"}, "admin"),
    ({"outcome": "could not check", "why": "App check timed out"}, None), ({"outcome": "could not check"}, None), ({"outcome": "failed", "tests_run": 2}, None),
    ({"outcome": "passed", "tests_run": 2}, None), (None, None),
])
def test_an_app_says_whether_its_settings_are_what_to_change(place, main, who):
    place.app.main_baseline = main
    assert place.client("admin").get(HOME).json()["apps"][0]["fix_in_settings"] == who


def test_after_the_approval_the_change_links_to_where_it_is_merged(place, github):
    run = _approved(place)
    link = {"href": "https://github.com/acme/portal/pull/42", "label": "Open it on GitHub"}
    words_now = _words(place, run)
    assert words_now["on_github"] == {**link, "is_next": True} and words_now["next"] == ["Someone who works on the app's code merges it on GitHub"]
    github.says[READ] = {"state": "closed", "merged": True, "head": {"sha": COMMIT}, "base": {"ref": "main"}}
    assert _words(place, run)["on_github"] == {**link, "is_next": False}


def test_before_the_approval_the_link_is_there_and_is_not_the_next_step(place, github):
    assert _words(place, place.check(waits=True))["on_github"]["is_next"] is False


@pytest.mark.parametrize("address", ["javascript:alert(1)", "http://github.com/acme/portal/pull/42"])
def test_only_a_safe_address_is_linked(place, github, address):
    run = place.check()
    run.because = {**run.because, "pr_url": address}
    place.db.flush()
    assert _words(place, run)["on_github"] is None


def test_when_only_github_was_silent_another_look_is_enough(place, github):
    run, failed = place.check(waits=True), place.check(suite("no tests found"), pull=43)
    github.says[READ] = "HTTP 500"
    assert (_words(place, run)["look_again"], _words(place, failed)["look_again"]) == (True, False)
    github.says[READ] = {"state": "open", "merged": False, "head": {"sha": COMMIT}, "base": {"ref": "main"}}
    assert _words(place, run)["look_again"] is False
