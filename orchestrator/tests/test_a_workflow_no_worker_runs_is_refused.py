"""``TASK_RUNNER_BACKEND`` names the runner of an install.

``execute-advanced`` refuses a workflow run where the runner is ``queued``
(``test_workflow_routes_read_the_callers_workspace``), and cloning a repository uses that runner's Redis client.
"""
from __future__ import annotations

import pytest

from config import config
from core.task_runner import factory, get_task_runner


@pytest.fixture
def backend(monkeypatch):
    def _named(name):
        monkeypatch.setattr(factory, "_runner_instance", None)
        monkeypatch.setattr(config, "TASK_RUNNER_BACKEND", name)
        return get_task_runner()
    return _named


def test_each_setting_still_names_its_runner(backend):
    assert backend("queued").backend_name == "queued" and hasattr(get_task_runner(), "_aredis")
    assert backend("local").backend_name == backend("").backend_name == "local"
    assert backend("kubernetes").backend_name == "local"
    with pytest.raises(ValueError, match="Unknown TASK_RUNNER_BACKEND"):
        backend("elsewhere")
