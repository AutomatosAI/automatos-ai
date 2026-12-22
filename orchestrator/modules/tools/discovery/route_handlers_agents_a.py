"""PRD-299 wave 4 (agents, part a): the handler of each new action, as it runs.

The executor's table (``PlatformActionExecutor``) takes these in: the five persona actions
(``handlers_personas``) and the three agent-setting actions (``handlers_agent_config``). Each handler is already
wrapped with its server key's rules where it has them.
"""
from __future__ import annotations

from typing import Callable, Dict

from modules.tools.discovery import handlers_agent_config, handlers_personas

HANDLERS: Dict[str, Callable] = {
    "platform_list_personas": handlers_personas.list_personas,
    "platform_get_persona": handlers_personas.get_persona,
    "platform_create_persona": handlers_personas.create_persona,
    "platform_update_persona": handlers_personas.update_persona,
    "platform_delete_persona": handlers_personas.delete_persona,
    "platform_set_agent_persona": handlers_agent_config.set_agent_persona,
    "platform_set_agent_model_config": handlers_agent_config.set_agent_model_config,
    "platform_set_agent_plugins": handlers_agent_config.set_agent_plugins,
}

__all__ = ["HANDLERS"]
