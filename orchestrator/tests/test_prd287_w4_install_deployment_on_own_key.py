"""PRD-287 Wave 4: a call on a workspace's own Azure key is never sent to the install's deployment.

The install names ``team-gpt`` on its own Azure. One workspace (``named``) names its own ``team-gpt`` on its
own key; one (``keyed``) has its own Azure key and named nothing; one (``plain``) has no Azure key. An agent
saved on the install's deployment while ``keyed`` was on the install's Azure, and run after it switched "use
my key" on, would send the install's deployment name to the workspace's own resource. So:

- a call on the workspace's own key (``is_byok``) to a deployment the install named and the workspace did
  not is refused before a client is built, with the sentence the model choice gives for that deployment
  (``model_choice.DEPLOYMENT_LANE_MESSAGES``, ``install_deployment_on_own_key``);
- a workspace on the install's Azure still calls the install's deployment; on its own key a workspace still
  calls the deployment it named itself, and a name the install never named;
- a passing answer is remembered for ``FOUND_TTL_SECONDS`` and dropped when the workspace names or removes
  the deployment; a refusal and a failed read are never remembered.

In-memory SQLite over the real tables (``helpers_prd287_w3_install_azure``); no network.
"""
from __future__ import annotations

from collections import OrderedDict
from types import SimpleNamespace

import pytest

from core import context_guard
from core.llm import own_server_models as own
from core.llm.clients.base import LLMConfig, LLMProvider
from core.llm.manager import LLMManager
from services.model_choice import DEPLOYMENT_LANE_MESSAGES, REASON_INSTALL_DEPLOYMENT_ON_OWN_KEY
from tests.helpers_prd287_w2_azure import (
    AZURE_ENDPOINT,
    DEPLOYMENTS,
    GPT_4O,
    GPT_4O_MINI,
    add_azure_workspace,
    add_catalogue_entry,
    azure_callable,
)
from tests.helpers_prd287_w3_install_azure import (
    INSTALL_ENDPOINT,
    INSTALL_KEY_VALUE,
    admin_client,
    install_has_azure,
    install_sessions,
    name_on_install,
)

NAME = "team-gpt"
OWN_KEY_VALUE = "az-" + "o1"  # made up
SENTENCE = DEPLOYMENT_LANE_MESSAGES[REASON_INSTALL_DEPLOYMENT_ON_OWN_KEY].format(name="Azure")
MESSAGES = [{"role": "user", "content": "hi"}]


class _ClientBuilt(Exception):
    """Raised where the client would be built: the call was let through."""


@pytest.fixture
def world(monkeypatch):
    azure_callable(monkeypatch)
    install_has_azure(monkeypatch)
    monkeypatch.setattr(context_guard, "_context_windows", OrderedDict())
    monkeypatch.setattr(own, "_not_named", {})
    monkeypatch.setattr(own, "_own_lane_clear", {})
    sessions = install_sessions()
    opened = []

    def _counted():
        opened.append(1)
        return sessions()

    monkeypatch.setattr(own, "_open_session", _counted)  # the call check reads in a session of its own
    db = sessions()
    add_catalogue_entry(db, GPT_4O)
    add_catalogue_entry(db, GPT_4O_MINI)
    named, keyed = add_azure_workspace(db, name="Named"), add_azure_workspace(db, name="Keyed")
    plain = add_azure_workspace(db, name="Plain", own_key=False)
    assert name_on_install(admin_client(sessions, plain), NAME, base_model="gpt-4o-mini").status_code == 201
    own_row = admin_client(sessions, named).post(DEPLOYMENTS, json={"model_id": NAME, "base_model": "gpt-4o"})
    assert own_row.status_code == 201, own_row.text
    db.expire_all()
    opened.clear()
    yield SimpleNamespace(db=db, sessions=sessions, named=named, keyed=keyed, plain=plain, opened=opened,
                          own_id=own_row.json()["id"])
    db.close()


def _own_key_call(model: str = NAME) -> LLMConfig:
    return LLMConfig(provider=LLMProvider.AZURE, model=model, api_key=OWN_KEY_VALUE, base_url=AZURE_ENDPOINT)


def _install_call(model: str = NAME) -> LLMConfig:
    return LLMConfig(provider=LLMProvider.AZURE, model=model, api_key=INSTALL_KEY_VALUE, base_url=INSTALL_ENDPOINT)


# ── refused, in the model choice's words ───────────────────────────────────


def test_on_its_own_key_a_call_to_the_installs_deployment_is_refused_in_the_model_choices_words(world):
    with pytest.raises(own.ModelNotAdded) as refused:
        own.refuse_a_model_not_added(_own_key_call(), world.keyed, True)

    assert str(refused.value) == SENTENCE
    assert SENTENCE == ("This deployment is on this install's Azure. This workspace calls Azure with its own key: "
                        "name the deployment under your own Azure, or switch off 'use my key' for Azure.")


def test_the_manager_refuses_it_before_a_client_is_built(world, monkeypatch):
    monkeypatch.setattr("services.credits.gate.before_platform_call", lambda **_kw: None)

    def _built(_config):
        raise _ClientBuilt()

    monkeypatch.setattr(LLMManager, "_create_provider", staticmethod(_built))
    manager = LLMManager(config=_own_key_call(), workspace_id=world.keyed, is_byok=True)

    with pytest.raises(own.ModelNotAdded) as refused:
        manager.generate_response_sync(MESSAGES)
    assert str(refused.value) == SENTENCE

    on_install = LLMManager(config=_install_call(), workspace_id=world.plain, is_byok=False)
    with pytest.raises(_ClientBuilt):  # a workspace on the install's Azure still calls it
        on_install.generate_response_sync(MESSAGES)


# ── what still goes ahead ──────────────────────────────────────────────────


def test_on_the_installs_azure_a_workspace_still_calls_the_installs_deployment(world):
    own.refuse_a_model_not_added(_install_call(), world.plain, False)
    own.refuse_a_model_not_added(_install_call(), world.keyed, False)


def test_on_its_own_key_a_workspace_calls_the_deployment_it_named_itself(world):
    own.refuse_a_model_not_added(_own_key_call(), world.named, True)


def test_on_its_own_key_a_name_the_install_never_named_goes_ahead(world):
    own.refuse_a_model_not_added(_own_key_call("prod-chat"), world.keyed, True)


# ── what is remembered ─────────────────────────────────────────────────────


def test_a_passing_answer_is_read_once_and_a_refusal_every_time(world):
    for _ in range(3):
        own.refuse_a_model_not_added(_own_key_call(), world.named, True)
    assert len(world.opened) == 1

    for _ in range(2):
        with pytest.raises(own.ModelNotAdded):
            own.refuse_a_model_not_added(_own_key_call(), world.keyed, True)
    assert len(world.opened) == 3


def test_a_removed_deployment_is_refused_at_once_on_its_own_key(world):
    own.refuse_a_model_not_added(_own_key_call(), world.named, True)  # its own: remembered as clear

    removed = admin_client(world.sessions, world.named).delete(f"{DEPLOYMENTS}/{world.own_id}")
    assert removed.status_code == 204

    with pytest.raises(own.ModelNotAdded) as refused:  # only the install's of the name is left
        own.refuse_a_model_not_added(_own_key_call(), world.named, True)
    assert str(refused.value) == SENTENCE


def test_a_failed_read_refuses_the_call_and_is_not_remembered(world, monkeypatch):
    def _broken():
        raise RuntimeError("database down")

    monkeypatch.setattr(own, "_open_session", _broken)
    with pytest.raises(own.ModelNotAdded) as refused:
        own.refuse_a_model_not_added(_own_key_call(), world.named, True)
    assert str(refused.value) == own.NAMED_CHECK_FAILED.format(model_id=NAME)
    assert own._own_lane_clear == {}
