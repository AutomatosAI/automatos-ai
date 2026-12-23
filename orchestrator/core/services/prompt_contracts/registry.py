"""Every stored prompt's contract, by slug, and the one way to fill a prompt in (PRD-294 §4.2).

``CONTRACTS`` holds the 33 contracts of §4.2's table and HARNESS's own (§4.7, ``harness-prompt-draft``); a slug
with no contract is not a stored prompt.
``fill_prompt`` replaces a contract's declared ``{name}`` tokens and nothing else, so a JSON example in a
prompt is sent as written and ``{{`` is text, not an escape.
"""
from __future__ import annotations

from types import MappingProxyType
from typing import Iterable, Mapping

from core.services.prompt_contracts.auto_chat import AUTO_CHAT_CONTRACTS
from core.services.prompt_contracts.contract import PromptContract, substitute
from core.services.prompt_contracts.harness import HARNESS_CONTRACTS
from core.services.prompt_contracts.reviews_summaries import REVIEW_SUMMARY_CONTRACTS
from core.services.prompt_contracts.routing_missions import ROUTING_MISSION_CONTRACTS


def _by_slug(contracts: Iterable[PromptContract]) -> Mapping[str, PromptContract]:
    table = {}
    for contract in contracts:
        if contract.slug in table:
            raise ValueError(f"Two prompt contracts share the slug {contract.slug!r}")
        table = {**table, contract.slug: contract}
    return MappingProxyType(table)


CONTRACTS: Mapping[str, PromptContract] = _by_slug(
    (*AUTO_CHAT_CONTRACTS, *ROUTING_MISSION_CONTRACTS, *REVIEW_SUMMARY_CONTRACTS, *HARNESS_CONTRACTS)
)


def get_contract(slug: str) -> PromptContract:
    """The contract of the stored prompt ``slug``. A slug with no contract raises ``KeyError``."""
    try:
        return CONTRACTS[slug]
    except KeyError:
        raise KeyError(f"No stored prompt has the slug {slug!r}") from None


def fill_prompt(slug: str, text: str, **values: object) -> str:
    """``text`` (the live version of ``slug``, or its default) with the contract's names filled in.

    ``values`` must name exactly the contract's placeholders: a missing or unknown name is the call
    site's mistake and raises ``ValueError``. Each ``{name}`` the contract declares is replaced by
    ``str(value)`` in one pass; every other brace is left exactly as written.
    """
    declared = get_contract(slug).placeholders
    given = frozenset(values)
    if given != declared:
        raise ValueError(
            f"Prompt {slug!r} fills {sorted(declared)}; the call gave {sorted(given)}"
        )
    return substitute(text, declared, values)
