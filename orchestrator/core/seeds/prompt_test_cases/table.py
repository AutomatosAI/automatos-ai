"""``STARTER_CASES``: every stored prompt's starter test cases, by slug (PRD-294 §4.5, US-202).

The table is put together here, in a file, so the seed can import it by the file's own path: the seed
fingerprint (``core/seeds/fingerprint.py``) hashes files, and its guard reads a seeder's imports as files.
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

__all__ = ["STARTER_CASES"]
