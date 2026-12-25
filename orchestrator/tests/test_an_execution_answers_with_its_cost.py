"""An execution's details carry its cost, read from the metadata stored with it. The column is ``execution_metadata``:
``metadata`` is SQLAlchemy's own on every model, and reading the cost from it failed the whole answer."""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from api.execution_history import format_execution_details
from core.models.core import WorkflowExecution


@pytest.mark.parametrize("stored, cost", [({"analytics": {"total_cost": 1.25}}, 1.25), ({}, 0), (None, 0)])
def test_the_cost_is_read_from_the_stored_metadata(stored, cost):
    execution = WorkflowExecution(id=7, workflow_id=3, status="completed", execution_metadata=stored)
    assert format_execution_details(execution, MagicMock())["metrics"]["cost"] == cost
