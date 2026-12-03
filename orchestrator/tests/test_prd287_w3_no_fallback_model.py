"""
PRD-287 D17: an agent's "Fallback Model" is gone, with the stored value's one reader.
====================================================================================

The web app's two "Fallback Model" controls are deleted (US-303). The value they stored,
``model_config.fallback_model_id``, had one reader: the agent factory's create path, which
retried the connection check on it. Nothing read it when an agent runs. That reader is
deleted, and the factory's model configuration no longer carries the value. The stored
JSON is left as it is: an older agent's row may still hold the key, and nothing reads it.

DB-free: the dataclass and the create path's source are read, nothing is built.
"""
import dataclasses
import inspect
import sys
from pathlib import Path

_orchestrator_root = Path(__file__).resolve().parent.parent
if str(_orchestrator_root) not in sys.path:
    sys.path.insert(0, str(_orchestrator_root))

from modules.agents.factory.agent_factory import AgentFactory, ModelConfiguration

FALLBACK_KEY = "fallback_model_id"


def test_model_configuration_has_no_fallback_field():
    """The factory's model configuration has no fallback model to read."""
    assert FALLBACK_KEY not in {field.name for field in dataclasses.fields(ModelConfiguration)}


def test_a_stored_fallback_is_not_carried():
    """An older row that still holds the key reads and writes without it."""
    stored = {"provider": "openrouter", "model_id": "x", FALLBACK_KEY: "y"}
    assert FALLBACK_KEY not in ModelConfiguration.from_dict(stored).to_dict()


def test_create_path_does_not_retry_on_a_fallback():
    """The connection check on create no longer tries a second model."""
    assert "fallback" not in inspect.getsource(AgentFactory.create_agent)
