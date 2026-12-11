"""A ticket filed by a person or a plain key carries no tag only the module host gives.

``with_module_tag`` dropped ``module:<id>`` and ``module-install`` from what a module's key
sent, and passed every other request's tags through untouched: a member or a plain key could
file a ticket marked as a module's, or as an install request. Those tags are dropped for them
too. The host's own install request (its source type, which no request may give) keeps them.
"""
from __future__ import annotations

from types import SimpleNamespace

from api import board_task_create
from services.module_host import install_request

NO_MODULE = SimpleNamespace(module_id=None)


def test_a_request_with_no_module_drops_the_hosts_tags():
    sent = {"tags": ["stock", "module:acme.stock", "module-install", "modules"], "source_type": "user"}

    assert board_task_create.with_module_tag(NO_MODULE, sent)["tags"] == ["stock", "modules"]
    assert sent["tags"] == ["stock", "module:acme.stock", "module-install", "modules"]   # the request is not changed


def test_the_hosts_own_install_request_keeps_its_tags():
    columns = {"tags": [install_request.INSTALL_TAG, "module:acme.stock"], "source_type": install_request.SOURCE_TYPE}

    assert board_task_create.with_module_tag(NO_MODULE, columns) is columns
