"""The architecture report of a well-connected project stops at the first cycles, and is worked out off the event loop."""
from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock

import networkx as nx
import pytest

import tests.conftest as _conftest

_conftest._restore_real_app_modules()

from modules.codegraph.analysis import architecture_analyzer as architecture  # noqa: E402

NODES = 8  # joined both ways, eight nodes have 16,064 cycles


@pytest.fixture
def project():
    graph = nx.complete_graph(NODES, create_using=nx.DiGraph)
    nx.set_node_attributes(graph, {n: f"shop.py::part_{n}" for n in graph}, "qualified_name")
    return graph


@pytest.fixture
def looked_for(monkeypatch):
    """The cycles taken from the search, and the threads that ran it."""
    seen, search = NS(cycles=0, threads=set()), nx.simple_cycles

    def _counted(graph):
        seen.threads.add(threading.get_ident())
        for cycle in search(graph):
            seen.cycles += 1
            yield cycle

    monkeypatch.setattr(architecture.nx, "simple_cycles", _counted)
    return seen


def test_the_search_stops_at_the_cycles_it_shows(project, looked_for):
    cycles = architecture.ArchitectureAnalyzer(None)._detect_cycles(project)

    assert len(cycles) == looked_for.cycles == architecture.MAX_CYCLES
    assert all(name.startswith("shop.py::part_") for cycle in cycles for name in cycle)


def test_the_report_is_worked_out_off_the_event_loop(project, looked_for, monkeypatch):
    db = MagicMock()
    db.execute.return_value.fetchone.return_value = NS(id=4, name="shop")
    analyzer = architecture.ArchitectureAnalyzer(db)
    monkeypatch.setattr(analyzer, "_build_graph", AsyncMock(return_value=project))

    async def report():
        return await analyzer.analyze(4, "ws-1"), threading.get_ident()

    found, loop_thread = asyncio.run(report())

    assert (found.total_nodes, len(found.cycles)) == (NODES, architecture.MAX_CYCLES)
    assert found.metrics["betweenness"]["count"] == NODES
    assert looked_for.threads and loop_thread not in looked_for.threads


def test_a_search_that_fails_is_logged_and_the_report_has_no_cycles(project, monkeypatch, caplog):
    def _fail(_graph):
        raise nx.NetworkXError("no search today")

    monkeypatch.setattr(architecture.nx, "simple_cycles", _fail)

    assert architecture.ArchitectureAnalyzer(None)._detect_cycles(project) == []
    assert "Could not look for dependency cycles" in caplog.text
