"""
PRD-287 US-303: Auto's settings say when Auto follows the install's default model.
=================================================================================

The closed field in Settings > Orchestrator draws "follows this install's default" from the LLM
block GET and PUT /api/workspaces/current/orchestrator return (``auto_llm_view``). The flag is the
row's own marker (``auto_model_sync.is_inheriting``), never a comparison the page makes. A save
writes only ``LLM_KEYS``, so the flag the page sends back never reaches the row.

DB-free: the view and the save's key filter are plain functions.
"""
import sys
from pathlib import Path

_orchestrator_root = Path(__file__).resolve().parent.parent
if str(_orchestrator_root) not in sys.path:
    sys.path.insert(0, str(_orchestrator_root))

from core.llm.auto_model_sync import WORKSPACE_CHOICE_SOURCE, inheriting_model_config
from services.orchestrator_auto_agent import FOLLOWS_INSTALL_DEFAULT, auto_llm_view, llm_update

ROUTE = {"provider": "openrouter", "model_id": "anthropic/claude-sonnet-5.5"}


def test_a_row_on_the_install_default_follows_it():
    assert auto_llm_view(inheriting_model_config(ROUTE))[FOLLOWS_INSTALL_DEFAULT] is True


def test_a_workspace_choice_does_not_follow_it():
    chosen = {**ROUTE, "source": WORKSPACE_CHOICE_SOURCE}
    assert auto_llm_view(chosen)[FOLLOWS_INSTALL_DEFAULT] is False


def test_a_row_stamped_with_another_route_no_longer_follows_it():
    moved = {**inheriting_model_config(ROUTE), "model_id": "openai/gpt-6.2-sol"}
    assert auto_llm_view(moved)[FOLLOWS_INSTALL_DEFAULT] is False


def test_the_flag_sent_back_by_a_save_is_never_written():
    assert FOLLOWS_INSTALL_DEFAULT not in llm_update({**ROUTE, FOLLOWS_INSTALL_DEFAULT: True})
