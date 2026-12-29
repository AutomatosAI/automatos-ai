"""PRD-320 US-108: the workflows a workspace is offered when it has none. Each is a file like any other, and is saved by a person."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Tuple

from services.workflow_engine import repeat
from services.workflow_engine.checks import CATALOGUE
from services.workflow_engine.format import parse

# The one we use ourselves comes first.
NAMES = ("change-to-live", "release-window", "new-starter", "order-fulfilment-webhook", "alert-triage-and-fix-loop")


@lru_cache(maxsize=1)
def offered() -> Tuple[Dict[str, Any], ...]:
    """Each example, with what it is for (the comment it starts with) and the agents a workspace needs for it."""
    return tuple(_one(name) for name in NAMES)


def _one(name: str) -> Dict[str, Any]:
    source = (Path(__file__).parent / f"{name}.yaml").read_text(encoding="utf-8")
    body = parse(source, CATALOGUE).body
    return {
        "name": name, "title": body["title"], "for": source.splitlines()[0].lstrip("# "), "source": source,
        "agents": list(dict.fromkeys(step["agent"] for step in repeat.iter_all_steps(body) if "agent" in step)),
    }


__all__ = ["offered"]
