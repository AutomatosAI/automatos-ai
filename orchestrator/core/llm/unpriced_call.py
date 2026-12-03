"""A model with no known price is not run on the install's key where the edition bills (PRD-287 D28, US-409).

The meter (``core.llm.usage_tracker.UsageTracker.track``) prices a call from, in order: the route's own row
(``source`` ``route``), another row of the same id (``model``), OpenRouter's catalogue cache
(``catalogue``), the static maps (``estimate``: Claude's list prices, Bedrock's table, the manager's
estimate map), and with none of them books it at nothing (``none``). It books the provider's own figure
for the call instead (``reported_cost``) whenever the provider sends one.

Where the edition bills, a call on the install's key that the meter would book at nothing is refused
before it is made (``refuse_an_unpriced_call``, called from ``LLMManager._credit_gate`` on the gate's
thread), with ``UnpricedModelError``, a credit stop whose sentence gives the way out. "No known price"
is exactly what the meter would conclude for the call:

* every one of the meter's sources counts, read by the meter's own function (``usage_tracker.resolve_price``)
  with the call's model and provider, on the install's key (``own_key`` false) and for no workspace: on the
  install's key the meter's answer is the same for every workspace (a workspace's own Azure deployment
  prices only a call on its own key), so no workspace's rows are read and one workspace's state never
  decides another's;
* a provider that reports its own cost for each call (the registry's ``reports_cost``: OpenRouter, whose
  client asks for ``usage.cost`` on every call) is never refused: the meter books what it reports;
* a provider that charges nothing (``price_multiplier`` 0: NVIDIA's trial, your own model server) is
  priced at nothing on purpose, not unknown, and is never refused.

Not checked at all (``services.credits.gate.exempt_from_credits``, the gate's own rule): a call on the
workspace's own key, a call tied to no workspace, any call where the edition does not bill, and platform
overhead that is never charged.

The answer for a provider and a model is kept for ``PRICE_ANSWER_TTL_SECONDS``, priced or not, so a call
reads the database for it at most once in that time in each process. So a refresh that brings a price lets
the model run within ``PRICE_ANSWER_TTL_SECONDS``, and a price removed stops it within the same bound.

A failed read fails closed: the call is refused with ``CHECK_FAILED`` and nothing is kept, so the next call
reads again. A database error here already fails the credit check that follows on an ask's first call, so
refusing costs no call that could otherwise run there, and inside an ask whose balance was read already it
keeps a call the meter could not price (nor record) from running on credits unseen.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger(__name__)

# How long an answer (priced, or not) is kept before the price is read again.
PRICE_ANSWER_TTL_SECONDS = 30.0
# The meter's word for a call it found no price for (``usage_tracker._route_price``).
NO_PRICE_SOURCE = "none"
UNKNOWN_MODEL = "unknown"

UNPRICED = "{model} has no published price, so it cannot be paid with credits. Use a key of your own for {provider}."
# Where the install keeps keys to itself (``WORKSPACE_KEYS_ALLOWED`` off, PRD-287 D14): no sentence asks for a key.
UNPRICED_KEYS_KEPT_TO_INSTALL = ("{model} has no published price, so it cannot be paid with credits. This "
                                 "install's administrator sets the keys.")
CHECK_FAILED = "Whether {model} has a published price could not be checked just now. Try again."

# (provider, model) -> (priced, when the answer expires on ``_clock``).
_answers: Dict[Tuple[str, str], Tuple[bool, float]] = {}
_clock = time.monotonic


class PriceCheckFailed(RuntimeError):
    """The price of a call's model could not be read: the call is refused, and nothing is kept."""


def refuse_an_unpriced_call(llm_config: Any, workspace_id: Any, is_byok: bool, purpose: Optional[str]) -> None:
    """Raise ``UnpricedModelError`` for a call the meter would book at nothing on the install's key where the
    edition bills; ``PriceCheckFailed`` when its price cannot be read. ``workspace_id``, ``is_byok`` and
    ``purpose`` are the credit gate's own. Reads the database on a miss: run it off the event loop."""
    from services.credits.gate import exempt_from_credits

    if exempt_from_credits(workspace_id, is_byok, purpose):
        return
    provider = _provider_value(llm_config)
    model = getattr(llm_config, "model", None) or UNKNOWN_MODEL
    if _priced_without_a_price(provider) or _priced(provider, model):
        return
    raise _unpriced(provider, model)


def _provider_value(llm_config: Any) -> str:
    """The provider as the meter names it (the config's ``LLMProvider`` value)."""
    provider = getattr(llm_config, "provider", None)
    return getattr(provider, "value", None) or UNKNOWN_MODEL


def _priced_without_a_price(provider: str) -> bool:
    """A provider the meter books without a price: one that reports each call's cost, or one that charges
    nothing (``price_multiplier`` 0)."""
    from core.llm.providers import get_spec, price_multiplier_for

    spec = get_spec(provider)
    return bool(spec is not None and spec.reports_cost) or price_multiplier_for(provider) <= 0


def _priced(provider: str, model: str) -> bool:
    """Does the meter know a price for ``model`` on ``provider``, on the install's key? Kept for
    ``PRICE_ANSWER_TTL_SECONDS``; a failed read is never kept."""
    key = (provider, model)
    kept = _answers.get(key)
    if kept is not None and kept[1] > _clock():
        return kept[0]
    priced = _read_priced(provider, model)
    _answers[key] = (priced, _clock() + PRICE_ANSWER_TTL_SECONDS)
    return priced


def _read_priced(provider: str, model: str) -> bool:
    """The meter's own price read (``usage_tracker.resolve_price``) for a call on the install's key, in a
    session of its own: priced unless it found no source."""
    from core.database.database import SessionLocal
    from core.llm.usage_tracker import resolve_price

    db = SessionLocal()
    try:
        price = resolve_price(db, model, provider, None, False)
    except Exception as exc:
        logger.exception("Could not read the price of %s on %s", model, provider)
        raise PriceCheckFailed(CHECK_FAILED.format(model=model)) from exc
    finally:
        db.close()
    return price.get("source") != NO_PRICE_SOURCE


def unpriced_sentence(provider: str, model: str) -> str:
    """``<model> has no published price, so it cannot be paid with credits. Use a key of your own for
    <Provider>.``; where the install keeps keys to itself, it says the install's administrator sets them."""
    from core.llm.no_key import provider_label
    from core.llm.providers import workspace_keys_allowed

    template = UNPRICED if workspace_keys_allowed() else UNPRICED_KEYS_KEPT_TO_INSTALL
    return template.format(model=model, provider=provider_label(provider))


def _unpriced(provider: str, model: str) -> Exception:
    from services.credits.routing import UnpricedModelError

    logger.info("A call for %s on %s was refused before it was made: no known price, on the install's key",
                model, provider)
    return UnpricedModelError(unpriced_sentence(provider, model), provider=provider, model=model)


def forget_prices() -> None:
    """Drop every kept answer (a test, or a refresh that wants its prices seen at once)."""
    _answers.clear()


__all__ = ["CHECK_FAILED", "PRICE_ANSWER_TTL_SECONDS", "PriceCheckFailed", "UNPRICED",
           "UNPRICED_KEYS_KEPT_TO_INSTALL", "forget_prices", "refuse_an_unpriced_call", "unpriced_sentence"]
