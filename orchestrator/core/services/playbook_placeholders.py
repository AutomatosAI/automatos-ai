"""A Playbook step's prompt as its agent reads it: its placeholders filled, and what the run was given ahead of it.

``{input}`` and ``{input.<field>}`` read the run's input (F055), ``{{name}}`` the input of that name or an earlier
step's answer (F130), ``{output_key}`` that answer. ``step_prompt`` builds the whole prompt; the executor
(``api.recipe_executor``) and a step's test (``services.workspace_prompts.render``) send the same one.
"""
from __future__ import annotations

import re
from typing import Any, Dict, FrozenSet, Iterable, List, Optional

from core.services.playbook_scratchpad import answer_for_next_step

# `{input}` and `{input.<field>}` — the placeholders a playbook step may use to
# reach what the run was given. Nothing else in a prompt is touched: a brace in
# a JSON example or a code sample is the author's text, not a variable.
_INPUT_PLACEHOLDER_RE = re.compile(r"\{input(?:\.[A-Za-z0-9_]+)?\}")


def substitute_playbook_input(template: str, input_data: Optional[Dict[str, Any]]) -> str:
    """Fill a step's input placeholders from the run's input.

    F055 (night 2, ticket #387): a step reading "…every price and tasting note
    in {input}" reached its agent verbatim. The engine understood only
    ``{input.<field>}``; the bare ``{input}`` — the thing a person naturally
    writes — passed straight through. It now means the whole input: the one
    field when there is one, the ``content`` of a trigger or upload when there
    is that, otherwise every field as ``key: value`` lines.
    """
    resolved = template
    if not input_data:
        return resolved
    for key, value in input_data.items():
        resolved = resolved.replace(f"{{input.{key}}}", str(value))
    if "{input}" in resolved:
        resolved = resolved.replace("{input}", _whole_input(input_data))
    return resolved


def _whole_input(input_data: Dict[str, Any]) -> str:
    if len(input_data) == 1:
        return str(next(iter(input_data.values())))
    if input_data.get("content"):
        return str(input_data["content"])
    return "\n".join(f"{key}: {value}" for key, value in input_data.items())


def unresolved_input_placeholders(text: str) -> List[str]:
    """Input placeholders still in ``text`` after substitution — each one is a
    variable the run did not supply."""
    return sorted(set(_INPUT_PLACEHOLDER_RE.findall(text or "")))


# `{{name}}` — a named blank (F130). Inner spaces allowed: `{{ name }}`.
_NAMED_BLANK_RE = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")


def fill_step_placeholders(
    template: str,
    input_data: Optional[Dict[str, Any]],
    answers: Optional[Dict[str, str]] = None,
) -> str:
    """Fill a step's placeholders: F055's ``{input}`` and ``{input.<field>}``,
    then (F130) ``{{name}}`` from the run's input of that name, else from the
    answer an earlier step stored under that ``output_key``, and ``{output_key}``
    from that answer.

    Night 4: ``{{date}}``, ``{{month}} {{year}}`` and ``{{roast_log_filename}}``
    reached the agents literally although the run supplied exactly those keys
    (B8, B27, B57), and step 2's ``{{price_per_kilo}}`` stayed blank after step 1
    stored "£22.00" under that key (B68). A blank that names neither is left as
    written: a prompt may be asking for a template.
    """
    resolved = substitute_playbook_input(template, input_data)
    answers = {key: answer_for_next_step(text) for key, text in (answers or {}).items() if text}
    values = {**answers, **{key: str(value) for key, value in (input_data or {}).items()}}
    resolved = _NAMED_BLANK_RE.sub(lambda m: values.get(m.group(1), m.group(0)), resolved)
    for key, text in answers.items():
        resolved = resolved.replace(f"{{{key}}}", text)
    return resolved


# What a run was given that names its ticket, told ahead of the step's prompt.
_TICKET_FIELDS = ("issue_key", "project", "summary", "issue_type", "priority")


def _lines_of(values: Dict[str, Any]) -> str:
    return "\n".join(f"- {key}: {value}" for key, value in values.items())


def _given_blocks(input_data: Dict[str, Any], prompt_took_nothing: bool) -> List[str]:
    """What the run was given, as blocks: its ticket's fields, and (when the prompt took nothing from the input)
    the trigger's text and its other fields."""
    content = input_data.get("content", "")
    fields = {key: value for key, value in input_data.items() if key not in ("content", "metadata")}
    ticket = {key: fields[key] for key in _TICKET_FIELDS if fields.get(key)}
    blocks = [f"## Ticket Reference\n{_lines_of(ticket)}"] if ticket else []
    if prompt_took_nothing and content:
        others = {key: value for key, value in fields.items() if key not in _TICKET_FIELDS}
        blocks = [*blocks, f"## Trigger Context\n{content}",
                  *([f"## Additional Metadata\n{_lines_of(others)}"] if others else [])]
    return blocks


def step_prompt(template: str, input_data: Optional[Dict[str, Any]],
                answers: Optional[Dict[str, str]] = None) -> str:
    """The step's prompt: ``template`` with its placeholders filled, after what the run was given."""
    filled = fill_step_placeholders(template, input_data, answers)
    blocks = _given_blocks(input_data or {}, filled == template)
    return "\n\n".join([*blocks, f"## Your Task\n{filled}"]) if blocks else filled


def placeholder_names(template: str, output_keys: Iterable[str] = ()) -> FrozenSet[str]:
    """The names ``template`` reads: ``field`` of ``{input.field}``, ``name`` of ``{{name}}``, and each of
    ``output_keys`` (the earlier steps') it holds in single braces. A bare ``{input}`` is not among them."""
    text = template or ""
    fields = (found[len("{input."):-1] for found in _INPUT_PLACEHOLDER_RE.findall(text) if found != "{input}")
    return frozenset((*fields, *_NAMED_BLANK_RE.findall(text), *(key for key in output_keys if f"{{{key}}}" in text)))


__all__ = [
    "fill_step_placeholders", "placeholder_names", "step_prompt", "substitute_playbook_input",
    "unresolved_input_placeholders",
]
