"""PRD-286 — ``platform_list_tools`` calls an app connected only when the workspace has connected it.

The listing read the agents' assignments: an app some agent had assigned was "connected" whether or
not anyone had signed in to it, and an app connected for the workspace that no agent had was not.
``connected_only`` filtered on the same reading. Both now read the workspace's ``active``
connections, as ``platform_list_connected_apps`` does. On the real database, on Wave 2's seed.
"""
from __future__ import annotations

import asyncio

from tests.test_prd286_w1_connected_means_connected import engine, two_workspaces  # noqa: F401 (fixtures)
from tests.test_prd286_w2_workspace_apps import w2  # noqa: F401 (fixture)


def _apps(session, workspace_id, **params):
    """Each listed app's name and whether the listing calls it connected."""
    from modules.tools.discovery.handlers_tools_llms import list_tools

    answer = asyncio.run(list_tools(session, workspace_id, {"category": "composio", **params}))
    assert answer["success"] is True, answer
    return {tool["name"]: tool["connected"] for tool in answer["tools"]}


def _connect(new_session, entity_id, app):
    """An active connection for an app no agent has."""
    from core.models.composio import ComposioConnection

    session = new_session()
    session.add(ComposioConnection(entity_id=entity_id, app_name=app, status="active", connection_id="ca_free"))
    session.commit()
    session.close()


def test_an_assigned_app_nobody_connected_is_not_connected(w2, new_session):  # noqa: F811
    listed = _apps(new_session(), w2.workspaces[0])

    assert listed[w2.app] is True     # an active connection
    assert listed[w2.need] is False   # two agents have it assigned; its connection is disconnected
    assert listed[w2.free] is False   # in the catalogue; nobody has it


def test_an_app_connected_for_the_workspace_that_no_agent_has_is_connected(w2, new_session):  # noqa: F811
    _connect(new_session, w2.entities[0], w2.free)

    mine, theirs = (_apps(new_session(), workspace) for workspace in w2.workspaces)

    assert mine[w2.free] is True
    assert theirs[w2.free] is False   # another workspace's connection is not this one's


def test_connected_only_lists_the_connected_apps_and_no_other(w2, new_session):  # noqa: F811
    listed = _apps(new_session(), w2.workspaces[0], connected_only=True)

    assert w2.app in listed and w2.need not in listed and w2.free not in listed
    assert all(listed.values())
