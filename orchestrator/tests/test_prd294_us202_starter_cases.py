"""PRD-294 Wave 2 (US-202): every stored prompt ships with 3 to 6 written starter cases.

* Exactly the contracts' slugs have cases, 3 to 6 each, with names unique within a prompt and at least one check
  (a literal to contain, a literal to forbid, or an expectation a judge reads).
* A section of Auto's system prompt takes the chat message only. A whole prompt takes every name its contract
  fills in, plus exactly what its call site sends beside the stored text, so the renderer can rebuild the call.
* A name the code fills in holds the code's own value (the no-answer token, the plan's size, the calibration
  limits, the checkpoint's answer keys), and every JSON-shaped input parses.
* The cases are examples written for the product: no email address, no web address but example.com, no phone
  number, no secret-shaped text and none of a list of real products' names.
* ``STARTER_CASES``, its tuples, each case and each case's input are read-only.

PURE: no database.
"""
from __future__ import annotations

import dataclasses
import json
import re

import pytest

from core.seeds.prompt_test_cases import STARTER_CASES, StarterCase
from core.services.prompt_contracts import CONTRACTS
from core.services.prompt_contracts.case_input import CALL_SITE_INPUTS
from modules.coordination import planner
from modules.memory import thread_checkpoint
from services import orchestrator_answers
from services.calibration import prompt as calibration
from services.calibration.model import MAX_LINE_CHARS, MAX_LINES, OFFERS

MIN_CASES, MAX_CASES = 3, 6
AUTO_SECTION_CATEGORY = "auto"
AUTO_SECTION_COUNT = 13
CHAT_INPUT = {"message"}

# What each whole prompt's call site sends beside the stored text is CALL_SITE_INPUTS, the one list the case
# routes, the seed and the runner read (core/services/prompt_contracts/case_input.py).
# Inputs that are JSON as the call site sends them.
JSON_INPUTS = {
    "mission-consistency": "task_outputs",
    "run-judge": "run_inputs",
    "watch-diagnosis": "evidence",
    "workspace-digest": "snapshot",
    "socials-compose": "material",
    "harness-prompt-draft": "failing_cases",
}

ALLOWED_HOST = "example.com"
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
WEB_ADDRESS = re.compile(r"(?:https?://|www\.)([^\s/\"'<>]+)", re.IGNORECASE)
BARE_DOMAIN = re.compile(r"\b((?:[a-z0-9-]+\.)+(?:com|net|org|io|co|app|dev|ai|uk|eu|biz|info))\b", re.IGNORECASE)
PHONE = re.compile(r"\+\d[\d\s().-]{7,}\d")
SECRET_SHAPES = (
    re.compile(r"\b(?:sk|pk|rk)[-_][A-Za-z0-9]{6,}"),
    re.compile(r"\bAKIA[0-9A-Z]{8,}"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{6,}"),
    re.compile(r"\bxox[abprs]-"),
    re.compile(r"BEGIN [A-Z ]*PRIVATE KEY"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._-]{8,}"),
)
# Words that mark text taken from real use or naming another firm's product: generic, never a partner or customer.
FORBIDDEN_WORDS = (
    "gmail", "hotmail", "yahoo", "outlook", "icloud", "linkedin", "facebook", "instagram", "tiktok", "twitter",
    "youtube", "whatsapp", "slack", "salesforce", "hubspot", "stripe", "shopify", "canva", "notion", "jira",
    "github", "google", "microsoft", "openai", "chatgpt", "real customer", "customer data", "confidential",
)


def _all_cases():
    return [(slug, case) for slug, cases in STARTER_CASES.items() for case in cases]


def _texts(case: StarterCase):
    return [case.name, *case.input.values(), *case.must_contain, *case.must_not_contain, case.expectation or ""]


def _is_auto_section(slug: str) -> bool:
    return CONTRACTS[slug].category == AUTO_SECTION_CATEGORY


def test_exactly_the_stored_prompts_have_cases():
    assert set(STARTER_CASES) == set(CONTRACTS)


@pytest.mark.parametrize("slug", sorted(CONTRACTS))
def test_each_prompt_has_three_to_six_cases_with_unique_names(slug):
    cases = STARTER_CASES[slug]
    names = [case.name for case in cases]
    assert MIN_CASES <= len(cases) <= MAX_CASES, f"{slug} has {len(cases)} cases"
    assert len(set(names)) == len(names), f"{slug} repeats a case name"
    assert all(name.strip() == name and name for name in names)


@pytest.mark.parametrize("slug,case", _all_cases())
def test_every_case_has_a_check(slug, case):
    assert isinstance(case, StarterCase)
    assert case.must_contain or case.must_not_contain or case.expectation, f"{slug}: {case.name} checks nothing"
    assert all(text.strip() for text in (*case.must_contain, *case.must_not_contain))
    if case.expectation is not None:
        assert case.expectation.strip().endswith("."), f"{slug}: {case.name} expectation is not a sentence"


def test_the_sections_of_autos_prompt_are_rows_one_to_thirteen():
    sections = {slug for slug in CONTRACTS if _is_auto_section(slug)}
    assert len(sections) == AUTO_SECTION_COUNT
    assert set(CALL_SITE_INPUTS) == set(CONTRACTS) - sections


@pytest.mark.parametrize("slug,case", _all_cases())
def test_a_case_input_is_what_the_renderer_needs(slug, case):
    assert all(isinstance(value, str) for value in case.input.values())
    if _is_auto_section(slug):
        assert set(case.input) == CHAT_INPUT
        assert case.input["message"].strip()
        return
    placeholders = set(CONTRACTS[slug].placeholders)
    assert not placeholders & CALL_SITE_INPUTS[slug], f"{slug}: a call-site input shadows a placeholder"
    assert set(case.input) == placeholders | CALL_SITE_INPUTS[slug], f"{slug}: {case.name}"


@pytest.mark.parametrize("slug,key", sorted(JSON_INPUTS.items()))
def test_json_inputs_parse(slug, key):
    for case in STARTER_CASES[slug]:
        json.loads(case.input[key])


def _values(slug: str, key: str) -> set:
    return {case.input[key] for case in STARTER_CASES[slug]}


def test_names_the_code_fills_in_hold_the_codes_own_values():
    assert _values("clarification-answer", "no_answer") == {orchestrator_answers._NO_ANSWER}
    assert _values("thread-checkpoint", "answer_format") == {thread_checkpoint.CHECKPOINT_ANSWER_FORMAT}
    for slug in ("task-decomposer", "mission-replanner"):
        assert _values(slug, "min_tasks") == {str(planner.MIN_TASKS)}
        assert _values(slug, "max_tasks") == {str(planner.MAX_TASKS)}
    assert _values("calibration", "max_lines") == {str(MAX_LINES)}
    assert _values("calibration", "line_chars") == {str(MAX_LINE_CHARS)}
    assert _values("calibration", "offers") == {str(OFFERS)}
    assert _values("calibration", "offer_chars") == {str(calibration.OFFER_CHARS)}
    assert _values("calibration", "language") <= set(calibration.LANGUAGE_NAMES.values())


def test_the_no_answer_case_requires_the_token_the_reply_is_read_for():
    required = {token for case in STARTER_CASES["clarification-answer"] for token in case.must_contain}
    assert orchestrator_answers._NO_ANSWER in required


def _hygiene_problems(text: str) -> list:
    hosts = [host.lower() for host in WEB_ADDRESS.findall(text)] + [d.lower() for d in BARE_DOMAIN.findall(text)]
    problems = [f"email {m}" for m in EMAIL.findall(text)]
    problems += [f"web address {h}" for h in hosts if h != ALLOWED_HOST and not h.endswith("." + ALLOWED_HOST)]
    problems += [f"phone {m}" for m in PHONE.findall(text)]
    problems += [f"secret shape {p.pattern}" for p in SECRET_SHAPES if p.search(text)]
    lowered = text.lower()
    problems += [f"word {w}" for w in FORBIDDEN_WORDS if re.search(rf"\b{re.escape(w)}\b", lowered)]
    return problems


@pytest.mark.parametrize("slug,case", _all_cases())
def test_no_case_holds_real_world_data(slug, case):
    problems = [problem for text in _texts(case) for problem in _hygiene_problems(text)]
    assert not problems, f"{slug}: {case.name}: {problems}"


def test_the_hygiene_check_catches_what_it_names():
    assert _hygiene_problems("write to someone@example.com")
    assert _hygiene_problems("see https://shop.example.org/menu")
    assert _hygiene_problems("our site harbour-bakery.co.uk")
    assert _hygiene_problems("call +00 000 000 0000")
    assert _hygiene_problems("post it on LinkedIn")
    assert not _hygiene_problems("the website is example.com, see https://example.com/menu")


def test_the_cases_are_read_only():
    _, case = _all_cases()[0]
    with pytest.raises(TypeError):
        STARTER_CASES["another-prompt"] = ()  # type: ignore[index]
    with pytest.raises(TypeError):
        case.input["message"] = "changed"  # type: ignore[index]
    with pytest.raises(dataclasses.FrozenInstanceError):
        case.name = "changed"  # type: ignore[misc]
    assert all(isinstance(cases, tuple) for cases in STARTER_CASES.values())
    assert all(isinstance(c.must_contain, tuple) and isinstance(c.must_not_contain, tuple) for _, c in _all_cases())
