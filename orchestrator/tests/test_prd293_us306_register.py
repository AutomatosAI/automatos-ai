"""PRD-293 US-306 (§4.8): the settings register holds every setting, and each entry tells the truth.

* Every row the seed writes, and every row an Alembic revision seeds, has an entry.
* Each file an entry names as a reader exists and holds the setting's name as text: the key; for a
  workspace setting, every segment of its path; for a key built at read time from a prefix
  (``credential_name_{provider}``), the prefix as the reader builds it.
* The committed dump (``reports/settings-register.json``) is the register, compared as parsed data.
* Every entry's section is one of the 24 (``core/settings_register/sections.py``, which takes the
  backend's one copy of ``SETTINGS_SECTION_IDS`` from ``core/settings_links.py``); no two entries share
  category and key; a secret names no default.
* Top P and the two penalties of both model tiers have no entry and are not in the dump (US-117).
* The entries nothing reads are exactly the ones listed here (PRD-293 §8): a new one fails until it
  is named, and a listed one that gains a reader fails until it leaves the list.

PURE: no database; reader files are read from the repository root.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

import core.seeds.seed_system_settings as seed_module
from core.settings_register import REGISTER, entries_in, entry_for
from core.settings_register.entry import CHANGED_BY, WORKSPACE_CATEGORY
from core.settings_register.sections import SECTION_IDS
from scripts.dump_settings_register import DUMP_PATH, build_dump

REPO = Path(__file__).resolve().parents[2]

# Keys a reader builds from a prefix: the reader holds the prefix and the opening of its f-string.
BUILT_KEY_PREFIXES = ("credential_name_",)

# Rows an Alembic revision seeds rather than seed_system_settings.
SEEDED_BY_REVISIONS = (
    ("voice", "live_enabled"),
    ("voice", "retell_api_key"),
    ("voice", "retell_webhook_secret"),
    ("voice", "retell_agent_id"),
    ("socials", "enabled"),
    ("socials", "media_actions"),
    ("socials", "post_actions"),
    ("composio", "denied_actions"),
)

# Seeded settings no file reads today (PRD-293 D14): none since US-111 gave reranking its one switch.
READ_BY_NOTHING: set = set()

# Settings that left the register with nothing reading them: top P and the two penalties of both model
# tiers (PRD-293 D18, US-117).
LEFT_THE_REGISTER = tuple(
    (tier, key)
    for tier in ("orchestrator_llm", "system_llm")
    for key in ("top_p", "frequency_penalty", "presence_penalty")
)


class _Query:
    def filter(self, *_clauses):
        return self

    def first(self):
        return None

    def all(self):
        return []


class _Session:
    """A fresh install: no stored row, so the seed adds each one."""

    def __init__(self):
        self.added = []

    def query(self, _model):
        return _Query()

    def add(self, obj):
        self.added.append(obj)

    def commit(self):
        pass

    def rollback(self):
        pass


@pytest.fixture
def seeded(monkeypatch) -> list:
    """(category, key) of every row a fresh, unlocked seed adds."""
    monkeypatch.setattr(seed_module, "active_seed_policy", lambda: None)
    db = _Session()
    seed_module.seed_system_settings(db)
    return [(row.category, row.key) for row in db.added]


def _needles(category: str, key: str) -> tuple[str, ...]:
    if category == WORKSPACE_CATEGORY:
        return tuple(key.split("."))
    for prefix in BUILT_KEY_PREFIXES:
        if key.startswith(prefix):
            return (prefix + "{",)
    return (key,)


def _reader_cases() -> list:
    return [
        pytest.param(entry.category, entry.key, reader, id=f"{entry.category}.{entry.key}:{reader}")
        for entry in REGISTER
        for reader in entry.readers
    ]


def test_every_seeded_row_has_an_entry(seeded):
    assert seeded, "the seed wrote nothing"
    assert [place for place in seeded if entry_for(*place) is None] == []


def test_the_seed_writes_only_the_entries_that_carry_a_seed(seeded):
    assert sorted(seeded) == sorted((e.category, e.key) for e in REGISTER if e.seed is not None)


@pytest.mark.parametrize("place", SEEDED_BY_REVISIONS, ids=".".join)
def test_every_row_a_revision_seeds_has_an_entry_and_no_second_seed(place):
    entry = entry_for(*place)
    assert entry is not None
    assert entry.seed is None


@pytest.mark.parametrize(("category", "key", "reader"), _reader_cases())
def test_each_reader_file_holds_the_settings_name(category, key, reader):
    path = REPO / reader
    assert path.is_file(), f"{reader} does not exist"
    text = path.read_text(encoding="utf-8")
    missing = [needle for needle in _needles(category, key) if needle not in text]
    assert missing == [], f"{reader} never names {missing} of {category}.{key}"


def test_the_entries_nothing_reads_are_exactly_the_known_ones():
    assert {(e.category, e.key) for e in REGISTER if not e.readers} == READ_BY_NOTHING


@pytest.mark.parametrize("place", LEFT_THE_REGISTER, ids=".".join)
def test_top_p_and_the_penalties_have_no_entry_and_are_not_in_the_dump(place):
    assert entry_for(*place) is None
    committed = json.loads(DUMP_PATH.read_text(encoding="utf-8"))
    assert place not in {(s["category"], s["key"]) for s in committed["settings"]}


def test_the_committed_dump_is_the_register():
    committed = json.loads(DUMP_PATH.read_text(encoding="utf-8"))
    assert committed == json.loads(json.dumps(build_dump()))


def test_the_dump_holds_every_field_but_the_seed_in_order():
    settings = build_dump()["settings"]
    assert [(s["category"], s["key"]) for s in settings] == sorted((e.category, e.key) for e in REGISTER)
    assert all("seed" not in s for s in settings)
    assert set(settings[0]) == {
        "category", "key", "section", "label", "changed_by", "readers", "secret", "default", "env", "advanced",
        "help",
    }


def test_the_section_list_is_the_25_sections():
    assert len(SECTION_IDS) == len(set(SECTION_IDS)) == 25


@pytest.mark.parametrize("entry", REGISTER, ids=lambda e: f"{e.category}.{e.key}")
def test_each_entry_names_a_section_and_who_changes_it(entry):
    assert entry.section in SECTION_IDS
    assert entry.changed_by in CHANGED_BY
    assert entry.label.strip()


def test_no_two_entries_share_category_and_key():
    counts = Counter((entry.category, entry.key) for entry in REGISTER)
    assert [place for place, count in counts.items() if count > 1] == []


def test_a_secret_names_no_default():
    secrets = [entry for entry in REGISTER if entry.secret]
    assert secrets, "the register holds no secret"
    assert [(e.category, e.key) for e in secrets if e.default is not None] == []


def test_entries_in_gives_a_sections_entries_in_order():
    limits = entries_in("limits")
    assert [e for e in REGISTER if e.section == "limits"] == list(limits)
    assert entries_in("no-such-section") == ()
    assert entry_for("no-such-category", "key") is None


def test_the_request_limits_carry_their_new_names_and_twins():
    assert entry_for("api_rate_limiting", "requests_per_window") is None
    assert entry_for("api_rate_limiting", "window_seconds") is None
    assert entry_for("api_rate_limiting", "requests_per_minute").env == "APP_RATE_LIMIT_PER_MINUTE"
    assert entry_for("api_rate_limiting", "server_key_requests_per_minute").env == "SERVER_KEY_REQUESTS_PER_MINUTE"
    assert entry_for("llm_cost_audit", "spend_ceiling_usd").env == "SPEND_CEILING_USD"


def test_the_log_format_is_the_environments_and_the_level_the_operators():
    assert entry_for("system_logging", "log_format").changed_by == "environment"
    assert entry_for("system_logging", "log_format").env == "LOG_FORMAT"
    assert entry_for("system_logging", "log_level").changed_by == "operator"
    assert entry_for("system_logging", "log_level").env == "LOG_LEVEL"


def test_proactive_mode_is_seeded_empty_so_the_environment_default_still_decides():
    entry = entry_for("proactive", "mode")
    assert entry.seed is not None and entry.default == ""
    assert entry.env == "PROACTIVE_MODE_DEFAULT"
    assert entry.section == "auto" and entry.advanced is True


def test_a_workspace_setting_is_a_managers_and_never_seeded():
    workspace = [entry for entry in REGISTER if entry.category == WORKSPACE_CATEGORY]
    assert entry_for(WORKSPACE_CATEGORY, "orchestrator.heartbeat.enabled") in workspace
    assert all(e.changed_by == "manager" and e.seed is None and not e.secret for e in workspace)
