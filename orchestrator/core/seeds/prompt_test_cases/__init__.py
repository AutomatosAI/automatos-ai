"""The starter test cases of the stored prompts (PRD-294 §4.5, US-202).

``STARTER_CASES`` holds, by prompt slug, the 3 to 6 written cases each stored prompt ships with. The seed
inserts them into ``system_prompt_test_cases`` when absent; an operator then adds, edits and deletes cases on
the screen. Every case is an example written for the product, never taken from real use.
"""
from __future__ import annotations

from types import MappingProxyType
from typing import Mapping, Tuple

from core.seeds.prompt_test_cases.auto_chat import AUTO_CHAT_CASES
from core.seeds.prompt_test_cases.auto_rules import AUTO_RULE_CASES
from core.seeds.prompt_test_cases.case import StarterCase
from core.seeds.prompt_test_cases.harness import HARNESS_CASES
from core.seeds.prompt_test_cases.missions import MISSION_CASES
from core.seeds.prompt_test_cases.reviews import REVIEW_CASES
from core.seeds.prompt_test_cases.routing import ROUTING_CASES
from core.seeds.prompt_test_cases.summaries import SUMMARY_CASES
from core.seeds.prompt_test_cases.workspace_content import WORKSPACE_CONTENT_CASES

_GROUPS = (AUTO_CHAT_CASES, AUTO_RULE_CASES, ROUTING_CASES, MISSION_CASES, REVIEW_CASES, SUMMARY_CASES,
           WORKSPACE_CONTENT_CASES, HARNESS_CASES)


def _merged(groups: Tuple[Mapping[str, Tuple[StarterCase, ...]], ...]) -> Mapping[str, Tuple[StarterCase, ...]]:
    table: dict = {}
    for group in groups:
        repeated = set(table) & set(group)
        if repeated:
            raise ValueError(f"Starter cases are given twice for {sorted(repeated)}")
        table = {**table, **group}
    return MappingProxyType(table)


STARTER_CASES: Mapping[str, Tuple[StarterCase, ...]] = _merged(_GROUPS)

__all__ = ["STARTER_CASES", "StarterCase"]
