"""Which inputs a Playbook step's own words read that its run was not given.

Read from the step's words as its author wrote them, never from the finished prompt: that also holds a command's
output, earlier answers and the trigger's text, where ``{input}`` is somebody's code, not a blank to fill. The run
(``api.recipe_executor``) and a step's test (``services.workspace_prompts.render``) both ask here.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional

from core.services.playbook_placeholders import substitute_playbook_input, unresolved_input_placeholders


def inputs_not_given(template: str, input_data: Optional[Mapping[str, Any]]) -> List[str]:
    """The ``{input}`` and ``{input.<field>}`` of ``template`` that ``input_data`` does not fill, sorted."""
    # The names alone decide it: a value may itself hold the text "{input}".
    names: Dict[str, Any] = dict.fromkeys(input_data or {}, "")
    return [blank for blank in unresolved_input_placeholders(template)
            if substitute_playbook_input(blank, names) == blank]


__all__ = ["inputs_not_given"]
