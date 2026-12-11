"""A blueprint's require_system_prompt and allowed_models rules read the fields an agent row has.

An agent's system prompt is its ``custom_persona_prompt`` (the column the agent tools write it to)
and its model id is ``model_config["model_id"]``. The agent stand-in below has only those fields,
so a check that reached for any other attribute would raise instead of giving a verdict.
No database: a small session stand-in hands back the agent and the blueprint.
"""
from __future__ import annotations

from types import SimpleNamespace
from uuid import uuid4

from services.blueprint_validator import check_authority, validate_agent


class _Query:
    def __init__(self, row):
        self._row = row

    def filter(self, *args, **kwargs):
        return self

    def first(self):
        return self._row


class _Session:
    """query(Agent) gives the agent; query(AgentBlueprint) gives the blueprint."""

    def __init__(self, agent, blueprint):
        self._agent = agent
        self._blueprint = blueprint

    def query(self, model):
        return _Query(self._agent if model.__name__ == "Agent" else self._blueprint)


def _agent(prompt=None, model_id=None):
    model_config = {"model_id": model_id} if model_id else None
    return SimpleNamespace(name="Writer", tags=[], custom_persona_prompt=prompt, model_config=model_config)


def _blueprint(rules):
    return SimpleNamespace(name="standard", rules=rules)


def test_require_system_prompt_fails_an_agent_whose_persona_prompt_is_empty():
    db = _Session(_agent(prompt=None), _blueprint({"require_system_prompt": True, "enforce_mode": "strict"}))

    result = validate_agent(db, uuid4(), 7)

    assert result["pass"] is False
    assert result["failures"] == ["Agent has no system prompt (or it's too short)"]
    allowed, violations = check_authority(db, uuid4(), 7)
    assert allowed is False
    assert violations == result["failures"]


def test_require_system_prompt_passes_an_agent_with_a_persona_prompt():
    db = _Session(_agent(prompt="You write clear release notes."), _blueprint({"require_system_prompt": True}))

    result = validate_agent(db, uuid4(), 7)

    assert result["pass"] is True
    assert result["failures"] == []


def test_allowed_models_warns_about_a_model_id_outside_the_list():
    db = _Session(_agent(model_id="vendor/model-b"), _blueprint({"allowed_models": ["vendor/model-a"]}))

    result = validate_agent(db, uuid4(), 7)

    assert result["pass"] is True
    assert result["warnings"] == ["Agent model 'vendor/model-b' not in allowed list: vendor/model-a"]


def test_allowed_models_says_nothing_about_a_model_id_on_the_list():
    db = _Session(_agent(model_id="vendor/model-a"), _blueprint({"allowed_models": ["vendor/model-a"]}))

    result = validate_agent(db, uuid4(), 7)

    assert result["warnings"] == []
