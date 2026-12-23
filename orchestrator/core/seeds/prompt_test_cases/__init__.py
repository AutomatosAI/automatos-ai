"""The starter test cases of the stored prompts (PRD-294 §4.5, US-202).

``STARTER_CASES`` holds, by prompt slug, the 3 to 6 written cases each stored prompt ships with. The seed
inserts them into ``system_prompt_test_cases`` when absent; an operator then adds, edits and deletes cases on
the screen. Every case is an example written for the product, never taken from real use. The table itself is
put together in ``table.py``.
"""
from __future__ import annotations

from core.seeds.prompt_test_cases.case import StarterCase
from core.seeds.prompt_test_cases.table import STARTER_CASES

__all__ = ["STARTER_CASES", "StarterCase"]
