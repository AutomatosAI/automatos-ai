"""PRD-287 US-301 (§4.3): the read the model popup uses, ``GET /api/marketplace/llm/catalog``.

What is pinned here (policy reasons and the install lock are in ``test_prd287_w3_catalog_policy``):

- with none of the new parameters the answer lists the same models, every field it carried before but
  ``is_installed`` and ``install_count`` (US-306) and ``capabilities``, ``recommended_for`` and ``is_featured``
  (US-505), plus the new ones;
- the order, the same for every purpose: the providers this workspace can call first, then each provider's
  suggested model, then the name, then the row id, so paging neither repeats nor skips a model; how often a
  model was installed or featured moves nothing;
- each model says whether this workspace can call it, who pays, its facts, whether it is the suggested
  model, and why it cannot be chosen (no key);
- the ``provider_groups`` block: every chat provider, callable first, each closed one with its reason and
  what a key would add; the key's state is the caller's own, never the provider's words, never another
  workspace's;
- each new parameter (``purpose``, ``callable_only``, ``accepts``, ``can``, ``who_pays``,
  ``include_no_tools``), and an unknown value of each is a 422;
- tool calling (D6) for ``auto`` and ``agent``, including tool calling that is not known (NULL);
- a workspace's own rows (a named Azure deployment) are listed for that workspace alone.

In-memory SQLite over the real tables, the real callable rule (``helpers_prd287_w3_read``).
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from services.model_choice import NOTE_MESSAGES, NOTE_NO_TOOL_CALLING, NOTE_TOOL_CALLING_NOT_KNOWN
from services.provider_access import PAYS_INSTALL_KEY, PAYS_OWN_KEY, REASON_MESSAGES, REASON_NO_KEY
from tests.helpers_prd287_w3_read import (
    add_model,
    add_workspace,
    by_id,
    catalog,
    install_key,
    open_world,
    own_key,
    routes,
    sqlite_sessions,
)

OPENAI = "openai"
ANTHROPIC = "anthropic"
OPENROUTER = "openrouter"
DEEPSEEK = "deepseek"
AZURE = "azure"
FACTS = {"input_modalities": ["text", "image"], "supports_json_mode": True, "supports_reasoning": False}


@pytest.fixture
def world(monkeypatch):
    """A workspace with its own Anthropic key (switch on); the install's OpenRouter key; no OpenAI key.

    Models: two on Anthropic, two on OpenRouter (one without tool calling, one whose tool calling is not
    known), two on OpenAI. Their install counts and the featured mark, which set the old order, are kept
    so the tests show they no longer move a model."""
    open_world(monkeypatch)
    sessions = sqlite_sessions()
    db = sessions()
    workspace = add_workspace(db)
    own_key(db, workspace, ANTHROPIC)
    install_key(monkeypatch, OPENROUTER)
    add_model(db, ANTHROPIC, "claude-a", name="Claude A", installs=5, modalities=["text", "image"],
              json_mode=True, reasoning=True, suggested=True)
    add_model(db, ANTHROPIC, "claude-b", name="Claude B", installs=1)
    add_model(db, OPENROUTER, "vendor/no-tools", name="No Tools", tools=False, installs=9, json_mode=True)
    add_model(db, OPENROUTER, "vendor/unknown-tools", name="Unknown Tools", tools=None, installs=1, featured=True)
    add_model(db, OPENAI, "gpt-a", name="GPT A", installs=3, vision=True, modalities=["text", "image", "file"])
    add_model(db, OPENAI, "gpt-b", name="GPT B", installs=3, reasoning=True)
    yield SimpleNamespace(db=db, sessions=sessions, workspace=workspace)
    db.close()


# Callable providers first (Anthropic on the workspace's key, OpenRouter on the install's; OpenAI has no key),
# then the suggested model (Claude A), then the name. "No Tools" has the most installs and comes third.
ORDER = [
    (ANTHROPIC, "claude-a"), (ANTHROPIC, "claude-b"), (OPENROUTER, "vendor/no-tools"),
    (OPENROUTER, "vendor/unknown-tools"), (OPENAI, "gpt-a"), (OPENAI, "gpt-b"),
]
# PRD-287 §4.3, US-306; the catalogue columns US-505 leaves with no reader
GONE_FIELDS = {"install_count", "is_installed", "capabilities", "recommended_for", "is_featured"}
FIELDS_BEFORE = {
    "id", "provider", "vendor", "serving_provider", "serving_provider_label", "route_label", "model_id",
    "display_name", "model_family", "description", "context_window", "max_output_tokens", "input_cost_per_1k",
    "output_cost_per_1k", "is_free", "price_known", "price_tier",
    "supports_functions", "supports_vision", "supports_streaming", "status", "sourcing", "category", "tags",
    "is_default", "is_suggested", "requires_plan",
    "key_available", "terms_note", "rate_limit_note", "input_modalities", "supports_json_mode",
    "supports_reasoning",
}
NEW_FIELDS = {"callable", "who_pays", "choosable", "not_choosable_reason", "note"}


# ── with no new parameter: what it answered before, plus the new fields ──────


def test_with_no_new_parameter_the_same_models_and_every_old_field_but_the_installed_ones(world):
    answer = catalog(world.sessions, world.workspace)

    assert routes(answer) == ORDER
    assert answer["total"] == len(ORDER)
    assert answer["providers"] == {ANTHROPIC: 2, OPENROUTER: 2, OPENAI: 2}
    assert {"provider_labels", "vendors", "last_synced", "syncable"} <= set(answer)
    for model in answer["models"]:
        assert FIELDS_BEFORE | NEW_FIELDS <= set(model), model["model_id"]
        assert not GONE_FIELDS & set(model), model["model_id"]
        assert model["note"] is None  # a list judges no tool calling
    assert routes(catalog(world.sessions, world.workspace, purpose="list")) == ORDER


def test_the_old_filters_and_paging_still_apply(world):
    assert routes(catalog(world.sessions, world.workspace, provider=OPENAI)) == [(OPENAI, "gpt-a"), (OPENAI, "gpt-b")]
    assert routes(catalog(world.sessions, world.workspace, limit=2, offset=1)) == ORDER[1:3]
    assert routes(catalog(world.sessions, world.workspace, search="Claude", sort_by="name")) == [
        (ANTHROPIC, "claude-a"), (ANTHROPIC, "claude-b")]


# ── the order (US-306) ──────────────────────────────────────────────────────


def test_the_providers_this_workspace_can_call_come_first_whatever_the_name(world):
    add_model(world.db, OPENAI, "aaa-first-by-name", name="AAA First By Name", installs=99, featured=True)
    add_model(world.db, ANTHROPIC, "zzz-last-by-name", name="ZZZ Last By Name")

    listed = routes(catalog(world.sessions, world.workspace))
    closed = [index for index, route in enumerate(listed) if route[0] == OPENAI]
    open_ = [index for index, route in enumerate(listed) if route[0] != OPENAI]

    assert max(open_) < min(closed)  # every callable provider's model before any closed one
    assert listed.index((ANTHROPIC, "zzz-last-by-name")) < listed.index((OPENAI, "aaa-first-by-name"))
    assert listed[0] == (ANTHROPIC, "claude-a")  # the suggested model leads its callable run
    assert routes(catalog(world.sessions, world.workspace, purpose="agent"))[0] == (ANTHROPIC, "claude-a")


def test_paging_through_models_of_one_name_neither_repeats_nor_skips_one(world):
    for index in range(5):  # the same name on both sides of the callable line: only the row id parts them
        add_model(world.db, ANTHROPIC, f"same-{index}", name="Same Name")
        add_model(world.db, OPENAI, f"same-closed-{index}", name="Same Name")
    whole = routes(catalog(world.sessions, world.workspace, limit=100))

    paged = []
    for offset in range(0, len(whole), 3):
        paged += routes(catalog(world.sessions, world.workspace, limit=3, offset=offset))

    assert paged == whole and len(set(paged)) == len(whole) == 16
    assert [route for route in whole if route[1].startswith("same-")] == (
        [(ANTHROPIC, f"same-{index}") for index in range(5)]
        + [(OPENAI, f"same-closed-{index}") for index in range(5)])


# ── each model ──────────────────────────────────────────────────────────────


def test_each_model_says_callable_who_pays_and_why_it_cannot_be_chosen(world):
    models = by_id(catalog(world.sessions, world.workspace))

    assert (models["claude-a"]["callable"], models["claude-a"]["who_pays"]) == (True, PAYS_OWN_KEY)
    assert (models["vendor/no-tools"]["callable"], models["vendor/no-tools"]["who_pays"]) == (True, PAYS_INSTALL_KEY)
    assert models["claude-a"]["choosable"] is True and models["claude-a"]["not_choosable_reason"] is None
    closed = models["gpt-a"]
    assert (closed["callable"], closed["who_pays"], closed["choosable"], closed["key_available"]) == (
        False, None, False, False)
    assert closed["not_choosable_reason"] == {"code": REASON_NO_KEY, "message": REASON_MESSAGES[REASON_NO_KEY]}


def test_each_model_carries_its_facts_and_whether_it_is_suggested(world):
    models = by_id(catalog(world.sessions, world.workspace))

    assert {key: models["claude-a"][key] for key in FACTS} == {**FACTS, "supports_reasoning": True}
    assert {key: models["claude-b"][key] for key in FACTS} == dict.fromkeys(FACTS)  # not known
    assert models["claude-a"]["is_suggested"] is True and models["claude-b"]["is_suggested"] is False


# ── the providers block ─────────────────────────────────────────────────────


def test_the_providers_block_lists_every_chat_provider_callable_first(world):
    from core.llm import providers as registry

    groups = catalog(world.sessions, world.workspace)["provider_groups"]

    assert sorted(g["provider"] for g in groups) == sorted(registry.chat_slugs())
    callable_flags = [g["callable"] for g in groups]
    assert callable_flags == sorted(callable_flags, reverse=True)  # every callable one before any closed one
    assert {g["provider"] for g in groups if g["callable"]} == {ANTHROPIC, OPENROUTER}
    labels = {g["provider"]: g["label"] for g in groups}
    assert labels[OPENAI] == registry.get_spec(OPENAI).label


def test_a_closed_provider_says_why_and_what_a_key_would_add(world):
    groups = {g["provider"]: g for g in catalog(world.sessions, world.workspace)["provider_groups"]}

    openai = groups[OPENAI]
    assert (openai["callable"], openai["who_pays"], openai["model_count"], openai["models_a_key_would_add"]) == (
        False, None, 2, 2)
    assert openai["reason"] == {"code": REASON_NO_KEY, "message": REASON_MESSAGES[REASON_NO_KEY]}
    anthropic = groups[ANTHROPIC]
    assert (anthropic["callable"], anthropic["who_pays"], anthropic["model_count"],
            anthropic["models_a_key_would_add"], anthropic["reason"]) == (True, PAYS_OWN_KEY, 2, 0, None)
    assert (groups[DEEPSEEK]["model_count"], groups[DEEPSEEK]["models_a_key_would_add"]) == (0, 0)


def test_only_bedrock_carries_the_region_the_installs_calls_go_to(world, monkeypatch):
    from config import config

    monkeypatch.setattr(config, "AWS_REGION", "eu-west-1")
    groups = {g["provider"]: g for g in catalog(world.sessions, world.workspace)["provider_groups"]}

    assert groups["bedrock"]["region"] == "eu-west-1"
    assert [g["provider"] for g in groups.values() if g["region"] is not None] == ["bedrock"]


def test_the_key_state_is_the_callers_own_and_never_the_providers_words(world):
    other = add_workspace(world.db, name="Other")
    own_key(world.db, other, DEEPSEEK, active=False, check_status="refused")
    own_key(world.db, world.workspace, OPENAI, switched_on=False, check_status="not_checked")

    mine = {g["provider"]: g for g in catalog(world.sessions, world.workspace)["provider_groups"]}
    theirs = {g["provider"]: g for g in catalog(world.sessions, other)["provider_groups"]}

    assert (mine[ANTHROPIC]["key_state"], mine[OPENAI]["key_state"], mine[DEEPSEEK]["key_state"]) == (
        "works", "not_checked", None)
    assert (theirs[DEEPSEEK]["key_state"], theirs[DEEPSEEK]["callable"], theirs[ANTHROPIC]["key_state"]) == (
        "refused", False, None)
    assert theirs[ANTHROPIC]["callable"] is False  # the first workspace's key opens nothing for another
    assert all("check_message" not in group for group in mine.values())


# ── the new parameters ──────────────────────────────────────────────────────


def test_callable_only_lists_only_what_this_workspace_can_call(world):
    assert routes(catalog(world.sessions, world.workspace, callable_only=True)) == [
        route for route in ORDER if route[0] != OPENAI]


def test_who_pays_lists_the_models_paid_that_way(world):
    assert routes(catalog(world.sessions, world.workspace, who_pays=PAYS_OWN_KEY)) == [
        (ANTHROPIC, "claude-a"), (ANTHROPIC, "claude-b")]
    assert {r[0] for r in routes(catalog(world.sessions, world.workspace, who_pays=PAYS_INSTALL_KEY))} == {OPENROUTER}
    assert routes(catalog(world.sessions, world.workspace, who_pays="free")) == []


def test_accepts_reads_what_a_model_takes_in(world):
    assert routes(catalog(world.sessions, world.workspace, accepts="image")) == [(ANTHROPIC, "claude-a"), (OPENAI, "gpt-a")]
    assert routes(catalog(world.sessions, world.workspace, accepts="file")) == [(OPENAI, "gpt-a")]
    assert routes(catalog(world.sessions, world.workspace, accepts="audio")) == []


@pytest.mark.parametrize("ability, listed", [
    ("tools", [(ANTHROPIC, "claude-a"), (ANTHROPIC, "claude-b"), (OPENAI, "gpt-a"), (OPENAI, "gpt-b")]),
    ("vision", [(OPENAI, "gpt-a")]),
    ("json", [(ANTHROPIC, "claude-a"), (OPENROUTER, "vendor/no-tools")]),
    ("reasoning", [(ANTHROPIC, "claude-a"), (OPENAI, "gpt-b")]),
])
def test_can_lists_the_models_that_say_they_can(world, ability, listed):
    assert routes(catalog(world.sessions, world.workspace, can=ability)) == listed


@pytest.mark.parametrize("params", [
    {"purpose": "chat"}, {"accepts": "smell"}, {"can": "fly"}, {"who_pays": "nobody"},
])
def test_an_unknown_value_is_refused_not_ignored(world, params):
    from tests.helpers_prd287_w3_read import CATALOG, client_for

    assert client_for(world.sessions, world.workspace).get(CATALOG, params=params).status_code == 422


# ── tool calling (D6) ───────────────────────────────────────────────────────


@pytest.mark.parametrize("purpose", ["auto", "agent"])
def test_for_auto_and_an_agent_models_without_tool_calling_are_left_out(world, purpose):
    listed = routes(catalog(world.sessions, world.workspace, purpose=purpose))

    assert listed == [route for route in ORDER if route[0] != OPENROUTER]


@pytest.mark.parametrize("purpose", ["auto", "agent"])
def test_shown_on_request_they_stay_choosable_and_carry_the_reason(world, purpose):
    answer = catalog(world.sessions, world.workspace, purpose=purpose, include_no_tools=True)
    models = by_id(answer)

    assert routes(answer) == ORDER
    assert models["vendor/no-tools"]["note"] == {
        "code": NOTE_NO_TOOL_CALLING, "message": NOTE_MESSAGES[NOTE_NO_TOOL_CALLING]}
    assert models["vendor/unknown-tools"]["note"] == {
        "code": NOTE_TOOL_CALLING_NOT_KNOWN, "message": NOTE_MESSAGES[NOTE_TOOL_CALLING_NOT_KNOWN]}
    for model_id in ("vendor/no-tools", "vendor/unknown-tools"):
        assert (models[model_id]["choosable"], models[model_id]["not_choosable_reason"]) == (True, None)
    assert models["claude-a"]["note"] is None


def test_a_list_shows_every_model_and_judges_no_tool_calling(world):
    answer = catalog(world.sessions, world.workspace, purpose="list", include_no_tools=False)

    assert routes(answer) == ORDER
    assert all(model["note"] is None for model in answer["models"])


# ── a workspace's own rows ──────────────────────────────────────────────────


def test_a_named_deployment_is_listed_for_the_workspace_that_named_it_alone(world):
    other = add_workspace(world.db, name="Other")
    third = add_workspace(world.db, name="Third")
    add_model(world.db, AZURE, "team-gpt", workspace_id=world.workspace, name="Ours")
    add_model(world.db, AZURE, "team-gpt", workspace_id=other, name="Theirs")

    def named(workspace):
        answer = catalog(world.sessions, workspace, provider=AZURE)
        groups = {g["provider"]: g for g in answer["provider_groups"]}
        return [m["display_name"] for m in answer["models"]], answer["providers"].get(AZURE), groups[AZURE]["model_count"]

    assert named(world.workspace) == (["Ours"], 1, 1)
    assert named(other) == (["Theirs"], 1, 1)
    assert named(third) == ([], None, 0)
