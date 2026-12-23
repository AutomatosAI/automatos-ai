"""PRD-270 US-270-05b: Auto knows the local edition's Settings › Cloud sync section (PRD-293 §4.1).

The section (where Marketplace themes sync from, the last Sync, Sync now) is the operator's, and the
page leaves it out while the Sync is off (``AUTOMATOS_CLOUD_URL=`` empty). Auto's prompt
(modules/context/sections/product_facts.py) names it in the same cases, among the Platform sections,
so Auto never sends an owner to a section that isn't there. F232's test holds the names to the list.
"""
from __future__ import annotations

from pathlib import Path

import pytest

ORCH = Path(__file__).resolve().parents[1]
SETTINGS = ORCH.parent / "frontend" / "components" / "settings"
SECTIONS = ORCH.parent / "frontend" / "lib" / "settings" / "sections.ts"
CLOUD = "https://api.automatos.app"


@pytest.fixture
def install(monkeypatch):
    from config import config

    def _set(local: bool, cloud_url: str) -> None:
        monkeypatch.setattr(config, "AUTH_EDITION", "local" if local else "saas")
        monkeypatch.setattr(config, "AUTOMATOS_CLOUD_URL", cloud_url)
    return _set


def test_a_local_install_with_the_sync_on_names_cloud_sync_before_about(install):
    from modules.context.sections.product_facts import edition_facts

    install(True, CLOUD)
    facts = edition_facts()
    assert "Settings has these sections: Profile, Notifications, Phones & devices, Theme, Look, Auto," in facts
    assert "Icons, Session mode, Cloud sync, About. There is no Billing" in facts


@pytest.mark.parametrize("cloud_url", ["", "   "])
def test_a_local_install_with_the_sync_off_does_not_name_it(install, cloud_url):
    from modules.context.sections.product_facts import edition_facts

    install(True, cloud_url)
    facts = edition_facts()
    assert "Cloud sync" not in facts
    assert "Icons, Session mode, About. There is no Billing" in facts
    # A local install has Models and API keys (PRD-293 D37), but not the rest of the Developer group (D20).
    assert "Auto, Models, Modules" in facts and "Socials, API keys, Prompts" in facts
    assert "Webhooks" not in facts and "Widget" not in facts


def test_the_hosted_edition_never_names_it(install):
    from modules.context.sections.product_facts import edition_facts

    install(False, CLOUD)
    facts = edition_facts()
    assert "Cloud sync" not in facts
    assert "Socials, API keys, Webhooks, Widget." in facts


def test_the_operators_sections_name_session_mode_and_cloud_sync_only_where_they_apply():
    from modules.context.sections.product_facts import (
        ABOUT_SECTION,
        CLOUD_SYNC_SECTION,
        PLATFORM_SECTIONS,
        SESSION_MODE_SECTION,
        operator_sections,
    )

    assert operator_sections(True, True) == (*PLATFORM_SECTIONS, SESSION_MODE_SECTION, CLOUD_SYNC_SECTION, ABOUT_SECTION)
    assert operator_sections(True, False) == (*PLATFORM_SECTIONS, SESSION_MODE_SECTION, ABOUT_SECTION)
    assert operator_sections(False, False) == (*PLATFORM_SECTIONS, ABOUT_SECTION)


def test_the_page_shows_cloud_sync_only_where_the_install_syncs_while_its_gate_says_so():
    """PRD-277 US-704, PRD-293 §4.1: Cloud sync is a section the operator has only where this install syncs
    (the local edition, or an enterprise install that switched it on) and the Sync is on, never by the page's
    edition test. Since US-213 the page reads "this install syncs" from the server's edition answer, whose
    ``cloud_sync`` is the same capability the hosted-services route gives the section itself."""
    sections = SECTIONS.read_text(encoding="utf-8")
    answer = (ORCH / "api" / "settings_overview.py").read_text(encoding="utf-8")
    read = (SECTIONS.parent / "overview.ts").read_text(encoding="utf-8")
    person = (SETTINGS / "shell" / "use-settings-person.ts").read_text(encoding="utf-8")
    panel = (SETTINGS / "sections" / "cloud-sync" / "cloud-sync-section.tsx").read_text(encoding="utf-8")
    assert '"cloud_sync": capabilities.calls_cloud_sync,' in answer
    assert "cloudSync: value.cloud_sync," in read
    assert "'cloud-sync': ({ edition, hosted }) => edition.cloudSync && hosted.cloudSyncOn," in sections
    assert "const asks = isOperator && isWorkspaceManager(role) && edition?.cloudSync === true" in person
    assert "on: asks && status.data?.enabled === true," in person
    assert "pending: asks && status.isInitialLoading," in person
    assert "const asks = useHostedService('cloudSync') === true && isWorkspaceManager(workspace?.role)" in panel
