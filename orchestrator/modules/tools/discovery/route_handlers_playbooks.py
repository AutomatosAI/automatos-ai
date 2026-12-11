"""PRD-299 wave 4 (playbooks): each new platform action's handler, by action name, for the executor's table.

Each handler is given as it must run: the Marketplace install and submit carry their key's rule
(``playbook_marketplace_key_writes.a_keys_call``) already.
"""
from __future__ import annotations

from typing import Callable, Dict

from modules.tools.discovery.handlers_playbook_marketplace import (
    browse_marketplace_playbooks,
    install_marketplace_playbook,
    submit_marketplace_playbook,
)
from modules.tools.discovery.handlers_playbook_runs import (
    analyze_playbook_execution,
    cancel_playbook_execution,
    rerun_playbook_execution,
)
from modules.tools.discovery.handlers_playbook_stats import get_playbook_stats

HANDLERS: Dict[str, Callable] = {
    "platform_get_playbook_stats": get_playbook_stats,
    "platform_analyze_playbook_execution": analyze_playbook_execution,
    "platform_cancel_playbook_execution": cancel_playbook_execution,
    "platform_rerun_playbook_execution": rerun_playbook_execution,
    "platform_browse_marketplace_playbooks": browse_marketplace_playbooks,
    "platform_install_marketplace_playbook": install_marketplace_playbook,
    "platform_submit_marketplace_playbook": submit_marketplace_playbook,
}

__all__ = ["HANDLERS"]
