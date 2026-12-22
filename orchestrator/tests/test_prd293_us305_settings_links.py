"""PRD-293 US-305 (§4.3): every Settings address the server writes is built by one helper.

``core/settings_links.settings_section_href`` writes ``/settings/<section>``, with its query and
anchor, for the same sections the web app's ``frontend/lib/settings/sections.ts`` lists. Stripe's
return address, a plan's purchase path and the readiness fixes go through it, and no server code
writes the old ``/settings?tab=<name>`` form.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from core.settings_links import SETTINGS_HREF, SETTINGS_SECTION_IDS, SETTINGS_SECTIONS, settings_section_href

ORCH = Path(__file__).resolve().parents[1]
REPO = ORCH.parent
SECTION_LIST = REPO / "frontend" / "lib" / "settings" / "sections.ts"
SECTION_ID = re.compile(r"\{ id: '([a-z-]+)', group: '[a-z]+'")
OLD_FORM = re.compile(r"[\"']/settings\?tab=")
SERVER_ROOTS = (ORCH, REPO / "services")
SKIPPED_PARTS = {"tests", "node_modules", ".venv", "venv", "site-packages", "__pycache__"}


def test_a_section_address_is_settings_then_the_section():
    assert SETTINGS_HREF == "/settings"
    assert settings_section_href("models") == "/settings/models"
    assert settings_section_href("phones-devices") == "/settings/phones-devices"


def test_parameters_are_encoded_and_the_anchor_follows_them():
    href = settings_section_href("models", {"model": "anthropic:claude opus"}, anchor="model-limit")
    assert href == "/settings/models?model=anthropic%3Aclaude+opus#model-limit"
    assert settings_section_href("billing", anchor="plans") == "/settings/billing#plans"


def test_a_section_settings_does_not_have_is_refused_where_it_is_written():
    for wrong in ("orchestrator", "model-keys", "system-settings", "", "billing/../admin"):
        with pytest.raises(ValueError):
            settings_section_href(wrong)


def test_the_server_knows_the_same_sections_as_the_web_app():
    listed = SECTION_ID.findall(SECTION_LIST.read_text(encoding="utf-8"))
    assert listed == list(SETTINGS_SECTION_IDS), "the same sections, in the same order"
    assert len(SETTINGS_SECTIONS) == 27


def test_stripe_comes_back_to_the_billing_section_marked_as_a_return(monkeypatch):
    from config import config
    from services.billing.checkout import BILLING_RETURN_PATH, return_url

    monkeypatch.setattr(config, "FRONTEND_URL", "https://studio.example.com/")
    assert BILLING_RETURN_PATH == "/settings/billing?checkout=return"
    assert return_url() == "https://studio.example.com/settings/billing?checkout=return"


def test_each_readiness_fix_opens_its_section():
    from services.readiness.items import ADD_KEY, ANSWER_PUSH, CHOOSE_MODEL, FIXES

    assert FIXES[CHOOSE_MODEL].href == "/settings/auto"
    assert FIXES[ADD_KEY].href == "/settings/models"
    assert FIXES[ANSWER_PUSH].href == "/settings/phones-devices"


def _server_sources():
    for root in SERVER_ROOTS:
        for path in root.rglob("*.py"):
            if not SKIPPED_PARTS.intersection(path.relative_to(root).parts):
                yield path


def test_no_server_code_writes_the_old_tab_address():
    offenders = [
        f"{path.relative_to(REPO)}:{number}"
        for path in _server_sources()
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1)
        if OLD_FORM.search(line)
    ]
    assert offenders == []
