"""The new text of a Playbook step's prompt, as ``platform_update_playbook_step`` is asked to change it."""
from __future__ import annotations

from typing import Any, Dict, List


def prompt_edit(current: str, params: Dict[str, Any], step_index: int):
    """The step prompt's new text and what the reply says about it, or a refusal.

    F134 (night 4): "update this step" re-sent the whole prompt from memory and
    dropped its safety lines (B79, B84). find/replace changes one passage and keeps
    the rest; a whole-prompt overwrite still works, and its reply names every
    line it dropped, so nothing goes silently.
    Returns ((new_text, change_note) or None, refusal or None).
    """
    find, replace, whole = params.get("find"), params.get("replace"), params.get("prompt_template")
    if find is None:
        if whole is None:
            return None, None
        dropped = _dropped_lines(current, whole)
        if not dropped:
            return (whole, "prompt_template replaced"), None
        shown = "; ".join(repr(line[:120]) for line in dropped[:10])
        more = f" (+{len(dropped) - 10} more)" if len(dropped) > 10 else ""
        return (whole, f"prompt_template replaced, and it dropped {len(dropped)} "
                       f"line{'s' if len(dropped) != 1 else ''}: {shown}{more}"), None
    if whole is not None:
        return None, "Pass find/replace or prompt_template, not both. Nothing changed."
    if replace is None:
        return None, "find needs replace (an empty string removes the text). Nothing changed."
    found = current.count(find) if find else 0
    if found != 1:
        where = "is not in" if found == 0 else f"appears {found} times in"
        return None, (f"The find text {where} step {step_index}'s prompt, so nothing changed. "
                      f"The prompt reads: {current[:300]!r}")
    return (current.replace(find, replace, 1), "prompt_template: one passage replaced"), None


def _dropped_lines(before: str, after: str) -> List[str]:
    kept = {line.strip() for line in after.splitlines()}
    return [line.strip() for line in before.splitlines() if line.strip() and line.strip() not in kept]


__all__ = ["prompt_edit"]
