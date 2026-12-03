"""A workspace's own key its provider refused: what it does to calls, and the sentence (PRD-287 D26, R4).

A key's state (``user_api_keys.check_status``) is ``refused`` once its provider refused it at Save, at Test,
in the daily check, or twice on a call (``core.llm.key_refusals``). With "use my key" on for that provider:

* **where the edition bills**, the workspace's calls to the provider stop with ``refused_key_sentence``:
  moving them to the install's key would spend credits the owner chose not to spend. The resolver refuses
  (``key_resolver.resolve_provider_key`` raises ``services.credits.routing.OwnKeyRefusedError``) and the
  callable rule answers not callable with the same sentence (``services.provider_access``, reason
  ``key_refused``);
* **where it does not bill**, the refused key is not used and the install's key takes over, as it does for
  a key that failed when saved: a refused row is not a usable row (``key_resolver.usable_own_key_clauses``).

A key that is ``works`` or ``not_checked`` is used as before; a Test or a Save that passes writes ``works``,
and the next call reads it (nothing on this path is cached).

The sentence names the key by the name it was saved under (``display_name``), never by the key itself.
"""
from __future__ import annotations

from typing import Any, Optional

# The most of a key's saved name a sentence shows; a longer one is cut.
KEY_NAME_SHOWN_LENGTH = 80
NAME_CUT = "…"

REFUSED_KEY_SENTENCE = ("{provider} refused {key}. Replace it in Settings, or switch off 'use my key' for "
                        "{provider} to run on credits.")
# The key as the sentence names it: by its saved name, else as the workspace's own key.
NAMED_KEY = 'your key "{name}"'
UNNAMED_KEY = "your own key"


def is_refused(row: Any) -> bool:
    """Is ``row`` (a ``user_api_keys`` row) a key its provider refused? A row with no state is not."""
    from core.models.model_catalog_columns import KEY_REFUSED  # at call time: the manager must not import models

    return getattr(row, "check_status", None) == KEY_REFUSED


def shown_name(name: Optional[str]) -> str:
    """A key's saved name as a sentence shows it: on one line, at most ``KEY_NAME_SHOWN_LENGTH`` long."""
    one_line = " ".join(str(name or "").split())
    if len(one_line) <= KEY_NAME_SHOWN_LENGTH:
        return one_line
    return one_line[:KEY_NAME_SHOWN_LENGTH - len(NAME_CUT)].rstrip() + NAME_CUT


def refused_key_sentence(provider: Optional[str], key_name: Optional[str]) -> str:
    """``Anthropic refused your key "Team key". Replace it in Settings, or switch off 'use my key' for
    Anthropic to run on credits.`` The provider by its label; the key by its saved name, never the key."""
    from core.llm.no_key import provider_label  # at call time: the registry imports the clients

    name = shown_name(key_name)
    key = NAMED_KEY.format(name=name) if name else UNNAMED_KEY
    return REFUSED_KEY_SENTENCE.format(provider=provider_label(provider), key=key)


__all__ = ["KEY_NAME_SHOWN_LENGTH", "NAMED_KEY", "REFUSED_KEY_SENTENCE", "UNNAMED_KEY", "is_refused",
           "refused_key_sentence", "shown_name"]
