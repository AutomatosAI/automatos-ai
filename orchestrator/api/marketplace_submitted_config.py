"""The configuration a workspace agent's Marketplace copy carries (POST /api/marketplace/submit).

A Marketplace listing is read by every workspace, so the copy keeps none of the
values that belong to the submitter's own workspace or computer:

- ``modules``: the workspace's module grants (``without_workspace_modules``);
- ``telemetry_datasources``: the workspace's telemetry datasource grants (``without_workspace_telemetry_datasources``);
- ``working_directory``: a folder on the submitter's computer (session agents);
- ``partner_packs``: partner packs installed in the submitter's workspace;
- ``mcp_servers``: MCP servers registered in the submitter's workspace.
"""
from typing import Any, Mapping

from core.cli_runtime import CONFIG_WORKING_DIRECTORY_KEY
from modules.tools.mcp_out.registry import AGENT_CONFIG_KEY as MCP_SERVERS_KEY
from modules.tools.partner.offer import CONFIG_KEY as PARTNER_PACKS_KEY
from services.dashboards.telemetry.agent_datasources import without_workspace_telemetry_datasources
from services.module_host.agent_modules import without_workspace_modules

SUBMITTER_ONLY_KEYS = (CONFIG_WORKING_DIRECTORY_KEY, PARTNER_PACKS_KEY, MCP_SERVERS_KEY)


def marketplace_configuration(configuration: Any) -> Any:
    """A copy of *configuration* for a Marketplace listing, without the submitter's own values.

    Anything that is not a mapping is returned as it is.
    """
    shared = without_workspace_telemetry_datasources(without_workspace_modules(configuration))
    if not isinstance(shared, Mapping):
        return shared
    return {key: value for key, value in shared.items() if key not in SUBMITTER_ONLY_KEYS}
