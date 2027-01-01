"""What is sensitive without anybody having to say so, what the page says it looked for, and where the next thing is done."""
from __future__ import annotations

from dataclasses import replace

import pytest

from config import config
from core.models.pdlc_apps import PdlcApp
from services.pdlc import plain_apps, plain_checks, plain_words as words
from services.pdlc.app_check import record_main_baseline, settings_mark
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
    ("src/LogInForm.tsx", (SIGN_IN,)), ("app/log_in.py", (SIGN_IN,)), ("authorizer.py", (SIGN_IN,)), ("middleware/authenticated.ts", (SIGN_IN,)),
    ("api/passwordreset.py", (SIGN_IN,)), ("src/userauth.py", (SIGN_IN,)), ("secrets.txt", (SIGN_IN,)), ("app/login/page.mdx", (SIGN_IN,)),
    ("services/pay/run.py", (PAYMENTS,)), ("lib/charges.rb", (PAYMENTS,)), ("src/paymentwebhook.py", (PAYMENTS,)),
    ("app/controllers/users_controller.rb", (PERSONAL,)), ("src/UserService.java", (PERSONAL,)), ("src/userRepository.ts", (PERSONAL,)),
    ("CustomerDto.cs", (PERSONAL,)), ("db/migrate/2020_create_users.rb", (PERSONAL,)), ("src/shippingAddress.ts", (PERSONAL,)),
    ("app/controllers/sessions_controller.rb", (SIGN_IN,)), ("src/SessionStore.ts", (SIGN_IN,)), ("src/userSessions.ts", (SIGN_IN,)),
    ("app/controllers/profiles_controller.rb", (PERSONAL,)), ("users_api.py", (PERSONAL,)),
])
def test_a_file_is_sensitive_by_its_own_name_or_its_folders(path, areas):
    assert areas_of(path) == areas
    risk = evaluate_risk([DiffFile(path)], check_outcome="passed")
    assert risk.tier == TIER_SENSITIVE and [one for one in risk.reasons if path in one] == list(risk.reasons)
    assert len(risk.reasons) == len(areas)


@pytest.mark.parametrize("path", [
    "src/author.py", "authors/list.py", "apps/customer-portal/src/index.ts", "src/UserMenu.tsx", "src/profiler.py", "design/tokens.ts",
    "src/signal/in.ts", "src/designer.ts", "src/accountant.ts", "src/checkouts.css", "src/card.tsx", "src/keys/shortcut.ts",
    "src/net/ip_address.py", "src/build_profiles.py", "src/logInfo.ts", "src/session_length_chart.ts", "public/locales/en/login.json",
    "user-service/src/index.ts", "packages/account-data/src/chart.ts", "components/UserTable.tsx",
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

@pytest.mark.parametrize(("tests", "field", "who"), [
    (suite("no tests found"), "tests", "admin"), (suite("passed (uncounted)"), "results", "editor"),
    (suite("could not check", log="App has no check_command configured."), "tests", "admin"),
    (suite("could not check", log="Setup command failed (exit 1)."), "setup", "admin"),
    (suite("could not check", log="Pull requests from forks are disabled for this app."), "forks", "admin"),
    # A new check may pass, so that comes first.
    (suite("could not check", log="App check timed out."), None, None), (suite("could not check", log="boom"), None, None),
    (suite("failed", failed=("tests.test_login::test_sign_in",)), None, None), (suite(), None, None),
])
def test_what_is_put_right_in_the_settings_links_to_that_field(place, github, tests, field, who):
    found = _words(place, place.check(tests))["settings"]
    if who is None:
        assert found is None
        return
    assert found == {"href": f"/pdlc/apps/{place.app.id}?settings={field}", "label": "Open the app's settings", "who": who, "changed_since": found["changed_since"]}


def test_settings_that_were_changed_after_the_check_are_said_to_be_and_nothing_else_is(place, github):
    run = place.check({**suite("no tests found"), "settings": settings_mark(place.app)})
    said = lambda: _words(place, run)["settings"]["changed_since"]  # noqa: E731
    record_main_baseline(place.db, place.app, {**suite("no tests found"), "log": ""})
    place.app.name = "Portal 2"
    place.db.flush()
    assert said() is False
    place.app.check_command = "npm run test:all"
    place.db.flush()
    assert said() is True


def test_a_check_from_before_its_settings_were_kept_says_nothing_about_them(place, github):
    run = place.check(suite("no tests found"))
    place.app.check_command = "npm run test:all"
    place.db.flush()
    assert _words(place, run)["settings"]["changed_since"] is False


def test_a_check_keeps_which_settings_it_ran_with():
    assert CATALOGUE["app.check"].spec.gives["settings"] == "text"
    app = PdlcApp(check_command="npm test", timeout_seconds=600)
    before = settings_mark(app)
    app.name = "Another name"
    assert settings_mark(app) == before != "" and settings_mark(None) == ""
    for field, value in (("junit_report_path", "reports/junit.xml"), ("default_branch", "trunk")):
        last = settings_mark(app)
        setattr(app, field, value)
        assert settings_mark(app) != last


def test_an_app_that_is_gone_has_no_settings_to_open(place, github):
    run = place.check(suite("no tests found"))
    place.db.delete(place.app)
    place.db.flush()
    assert _words(place, run)["settings"] is None


@pytest.mark.parametrize(("main", "field", "who"), [
    ({"outcome": "no tests found"}, "tests", "admin"), ({"outcome": "passed (uncounted)"}, "results", "editor"),
    ({"outcome": "could not check", "why": "Setup command failed"}, "setup", "admin"),
    ({"outcome": "could not check", "why": "App check timed out"}, None, None), ({"outcome": "could not check"}, None, None),
    ({"outcome": "failed", "tests_run": 2}, None, None), ({"outcome": "passed", "tests_run": 2}, None, None), (None, None, None),
])
def test_an_app_says_what_in_its_settings_has_to_change(place, main, field, who):
    place.app.main_baseline = main
    found = place.client("admin").get(HOME).json()["apps"][0]["fix_in_settings"]
    assert found == ({"field": field, "who": who, "changed_since": False} if who else None)


def test_an_app_says_when_its_settings_were_changed_after_its_last_check(place):
    def said():
        app = place.client("admin").get(HOME).json()["apps"][0]
        return app["fix_in_settings"]["changed_since"], app["fix"]
    record_main_baseline(place.db, place.app, suite("no tests found"))
    place.app.name = "Portal 2"
    place.db.flush()
    assert said() == (False, plain_apps.fix({"outcome": "no tests found"}, is_checking=False, has_command=True))
    place.app.check_command = "npm run test:all"
    place.db.flush()
    assert said() == (True, "Its settings were changed after the last check. Check it again.")


def test_a_change_links_to_where_it_is_merged_before_its_approval_and_after(place, github):
    link = {"href": "https://github.com/acme/portal/pull/42", "label": "Open it on GitHub"}
    assert _words(place, place.check(waits=True))["on_github"] == link
    after = _words(place, _approved(place))
    assert after["on_github"] == link and after["next"] == ["Someone who works on the app's code merges it on GitHub"]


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
