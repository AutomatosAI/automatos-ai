"""A Playbook step fails for an input its run was not given, never for text that only looks like a blank.

The check read the finished prompt: a step whose command printed code holding ``{input}``, or whose earlier step
quoted some, failed with "this run was not given that field", and with it the run.
"""
from __future__ import annotations

import pytest

from api import recipe_executor as rex
from services.playbook_missing_inputs import inputs_not_given
from services.workspace_prompts import render
from tests.helpers_playbook_run import done, run_playbook
from tests.test_prd307_w3_prompt_render import _call

CODE = "return <Form>{input}</Form>  # {input.name}"


def _step(order, prompt, **extra):
    return {"step_id": f"s{order}", "order": order, "agent_id": 7, "prompt_template": prompt,
            "error_handling": "stop", "max_retries": 0, **extra}


@pytest.fixture
def prints_code(monkeypatch):
    class _Workspace:
        def __init__(self, workspace_id):
            pass

        async def exec_command(self, **kwargs):
            return {"exit_code": 0, "stdout": CODE}

    async def _checkout(*args):
        return None

    monkeypatch.setattr("core.workspace_client.WorkspaceClient", _Workspace)
    monkeypatch.setattr(rex, "refresh_install_checkout", _checkout)


@pytest.mark.parametrize("template, given, missing", [
    ("Summarise {input}", None, ["{input}"]),
    ("Summarise {input}", {}, ["{input}"]),
    ("Summarise {input}", {"content": ""}, []),
    ("Summarise {input}", {"content": CODE}, []),               # the value's own braces are data
    ("Tell {input.city} about {input.day}", {"city": "Porto"}, ["{input.day}"]),
    ("Reply with {\"input\": 1}", None, []),
])
def test_what_a_step_reads_that_its_run_was_not_given(template, given, missing):
    assert inputs_not_given(template, given) == missing


def test_a_commands_output_an_earlier_answer_and_the_trigger_may_hold_braces(monkeypatch, prints_code):
    steps = [_step(1, "Review the change.", output_key="review", pre_exec="git diff"), _step(2, "Post {review}.")]
    calls = []

    execution, _card = run_playbook(monkeypatch, outcomes=[done(f"Found: {CODE}"), done("Posted.")], step_seconds=1,
                                    exec_config={}, steps=steps, calls=calls, input_data={"content": CODE})

    assert execution.status == "completed", execution.error_message
    assert all(CODE in call["clean_prompt"] for call in calls)


def test_a_blank_of_the_steps_own_still_stops_it(monkeypatch):
    calls = []
    execution, _card = run_playbook(monkeypatch, outcomes=[], step_seconds=1, exec_config={}, calls=calls,
                                    steps=[_step(1, "Tell them about {input.day}.")],
                                    inputs={"day": {"required": False}})  # so the run is not stopped to ask for it

    assert calls == [] and execution.status == "failed"
    assert "Step 1 uses {input.day}, but this run was given no input." in execution.error_message


def test_a_prompts_test_reads_the_same_blanks_as_its_run():
    case = {"input": "", "previous_steps": "", "answer_1": CODE}
    prompt, _given = render._filled(_call(), "Review {answer_1}.", case)
    assert prompt == f"Review {CODE}."
