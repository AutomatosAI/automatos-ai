"""PRD-324 Wave 1 adversarial hardening & regression tests."""
from __future__ import annotations

import json

import pytest

from core.models.workflow_definitions import FAILED, FINISHED, WorkflowRun
from services.workflow_engine import again, journal, move, start, store, views
from services.workflow_engine.checks import CATALOGUE, catalogue
from services.workflow_engine.checks.base import Check
from services.workflow_engine.compare import compare
from services.workflow_engine.format import BadWorkflow, CheckSpec, kinds, parse, transform

pytest_plugins = ("tests.helpers_prd320",)


def _make_flow(facts: str, steps: str, name: str = "prd324-test") -> str:
    return (
        f"name: {name}\n"
        f"title: PRD-324 Test\n"
        f"about: test\n"
        f"facts: {facts}\n"
        f"starts: {{by: hand}}\n"
        f"steps:\n{steps}\n"
    )


def _drive(db, run_id, world, *, now=None, rounds=12):
    """Advance a run and dispatch outside claims until idle or terminal."""
    return world.go(run_id)


@pytest.fixture
def db(world):
    with world.sessions() as session:
        yield session


# =================================================================================================
# US-101: Pure-stdlib `transform` step & bounded `json` kind
# =================================================================================================

def test_review_repeat_may_fail_honors_full_gives_contract(world, db, outside_system, monkeypatch):
    calls = {"n": 0}

    async def maybe_pass(call):
        calls["n"] += 1
        return {"ok": calls["n"] >= 5, "val": f"v{calls['n']}"}

    spec = CheckSpec(takes={"attempt": "number"}, gives={"ok": "yes/no", "val": "text"})
    monkeypatch.setitem(catalogue._CHECKS, "test.maybe", Check(spec, "Maybe", "Maybe", maybe_pass))

    src = _make_flow(
        "{repo: text}",
        """  - id: loop
    title: May-fail loop
    may_fail: true
    repeat:
      max_attempts: 2
      until: {fact: chk.ok, eq: true}
      export:
        val: {from: chk.val, default: "fallback"}
      body:
        - {id: chk, title: Check, check: test.maybe, with: {attempt: "${attempt}"}}
  - id: after-it
    title: After loop
    after: [loop]
    transform:
      sets:
        msg: "concat(to_text(loop.failed), ':', to_text(loop.succeeded), ':', loop.val)"
    gives:
      msg: text""",
        name="prd324-mayfail",
    )
    found = store.create(db, world.id, src, saved_by=world.people["admin"])
    db.commit()
    run = start.start(db, world.id, found.definition_id, {"repo": "acme/app"}, start.Starter(world.people["admin"], "admin"))
    db.commit()
    _drive(db, run.id, world)
    db.expire_all()
    run = db.get(WorkflowRun, run.id)
    assert run.state == FINISHED, run.outcome
    assert journal.entry(run, "after-it")["gave"]["msg"] == "true:false:fallback"

    # Success case also includes failed=False, error=""
    calls["n"] = 10
    run2 = start.start(db, world.id, found.definition_id, {"repo": "acme/app"}, start.Starter(world.people["admin"], "admin"))
    db.commit()
    _drive(db, run2.id, world)
    db.expire_all()
    run2 = db.get(WorkflowRun, run2.id)
    assert run2.state == FINISHED
    assert journal.entry(run2, "loop")["gave"]["failed"] is False
    assert journal.entry(run2, "loop")["gave"]["error"] == ""


def test_review_repeat_people_card_and_notices_and_skipped_inner_refs(world, db, outside_system, monkeypatch):
    from datetime import timedelta
    from services.workflow_engine import notices

    src = _make_flow(
        "{repo: text}",
        """  - {id: prep, title: Prep, tell: [role:viewer], says: starting}
  - id: loop
    title: Human retry loop
    after: [prep]
    repeat:
      max_attempts: 2
      body:
        - {id: ask-human, title: Check status, people: [role:editor], does: "Confirm ${repo}"}""",
        name="prd324-people-loop",
    )
    found = store.create(db, world.id, src, saved_by=world.people["admin"])
    db.commit()
    run = start.start(db, world.id, found.definition_id, {"repo": "acme/app"}, start.Starter(world.people["admin"], "admin"))
    db.commit()
    move.advance(db, run.id)
    db.expire_all()
    view = views.run(db, world.id, run.id, world.people["editor"])
    assert len(view["cards"]) == 1
    assert view["cards"][0]["step"] == "loop@1:ask-human"
    assert view["steps"]["loop"]["repeat"]["attempts"][0]["steps"]["ask-human"]["title"] == "Check status"

    # notices.remind finds open inner WORK card
    moving = move.hold(db, run.id, now=move.hold(db, run.id).now + timedelta(days=2))
    notices.remind(moving)
    assert any(c.details["step"] == "loop@1:ask-human" for c in moving.tell)
    db.rollback()

    # Compile-time rejection when until/export references a skippable inner step
    bad_until = _make_flow(
        "{flag: yes/no}",
        """  - id: loop
    title: Bad until
    repeat:
      max_attempts: 2
      until: {fact: opt.done, eq: true}
      body:
        - {id: opt, title: Opt, when: {fact: flag, eq: true}, tell: [role:viewer], says: hi}""",
    )
    with pytest.raises(BadWorkflow, match="may have been skipped"):
        parse(bad_until, CATALOGUE)

    bad_export = _make_flow(
        "{flag: yes/no}",
        """  - id: loop
    title: Bad export
    repeat:
      max_attempts: 2
      export:
        out: opt.told
      body:
        - {id: opt, title: Opt, when: {fact: flag, eq: true}, tell: [role:viewer], says: hi}""",
    )
    with pytest.raises(BadWorkflow, match="may have been skipped"):
        parse(bad_export, CATALOGUE)


def test_review_transform_upstream_json_and_is_type_ordered_and_path_skipped():
    src = _make_flow(
        "{raw: json, n: number, ts: time}",
        """  - id: first
    title: First transform
    transform:
      sets:
        picked: "pick(raw, ['service', 'env'])"
    gives:
      picked: json
  - id: second
    title: Second transform
    after: [first]
    transform:
      sets:
        svc: "upper(coalesce(first.picked.service, 'none'))"
    gives:
      svc: text
  - {id: num-branch, title: NumType, after: [second], when: {fact: n, is_type: number}, tell: [role:viewer], says: num}
  - {id: time-branch, title: TimeType, after: [second], when: {fact: ts, is_type: time}, tell: [role:viewer], says: time}""",
    )
    body = parse(src, CATALOGUE).body
    sim = views.path(body, CATALOGUE, {"raw": {"service": "billing", "env": "prod"}, "n": 3, "ts": "2026-01-01T00:00:00+00:00"})
    assert sim["transformed"]["second"]["svc"] == "BILLING"
    assert sim["skipped"] == []
    # Empty named on number/time in compare() must not raise IndexError
    assert compare(body, body, CATALOGUE)["changes"] == []
    sim_empty = views.path(body, CATALOGUE, {})
    assert "skipped" in sim_empty


def test_review_regex_limit_fail_closed_outside_and_api_422(world, db, outside_system, monkeypatch):
    from fastapi import HTTPException
    from api.workflow_errors import said_plainly

    async def huge_reply(call):
        return {"text": "a" * 600}

    spec = CheckSpec(takes={"q": "text"}, gives={"text": "text"})
    monkeypatch.setitem(catalogue._CHECKS, "test.huge", Check(spec, "Huge", "Huge", huge_reply))

    src = _make_flow(
        "{q: text}",
        '  - {id: c, title: Check, check: test.huge, with: {q: "${q}"}, expect: {fact: text, matches: "^a+$"}}',
        name="prd324-re-limit",
    )
    found = store.create(db, world.id, src, saved_by=world.people["admin"])
    db.commit()
    run = start.start(db, world.id, found.definition_id, {"q": "x"}, start.Starter(world.people["admin"], "admin"))
    db.commit()
    _drive(db, run.id, world)
    db.expire_all()
    run = db.get(WorkflowRun, run.id)
    assert run.state == FAILED
    assert "512" in run.outcome

    # api.workflow_errors maps RegexLimitError -> 422
    from services.workflow_engine.format.safe_regex import RegexLimitError

    with pytest.raises(HTTPException) as exc:
        with said_plainly():
            raise RegexLimitError("input length 600 exceeds 512 chars")
    assert exc.value.status_code == 422


def test_review_transform_dos_hardening():
    # Empty old string in replace
    with pytest.raises(transform.TransformError):
        transform.evaluate_step({"sets": {"r": "replace(a, '', b)"}}, {"r": kinds.TEXT}, {"a": "a" * 1000, "b": "b" * 100})
    # Multi-byte UTF-8 replace expansion > 64 KiB
    with pytest.raises(transform.TransformError):
        transform.evaluate_step({"sets": {"r": "replace(a, 'x', 'éé')"}}, {"r": kinds.TEXT}, {"a": "x" * 20_000})
    # join cumulative UTF-8 byte budget
    with pytest.raises(transform.TransformError):
        transform.evaluate_step({"sets": {"r": "join(xs, '|')"}}, {"r": kinds.TEXT}, {"xs": ["a" * 200] * 400})
    # to_json cumulative byte budget
    with pytest.raises(transform.TransformError):
        transform.evaluate_step({"sets": {"r": "to_json(xs)"}}, {"r": kinds.TEXT}, {"xs": ["a" * 200] * 400})
    # unique cumulative byte budget
    with pytest.raises(transform.TransformError):
        transform.evaluate_step({"sets": {"r": "unique(xs)"}}, {"r": kinds.JSON}, {"xs": [f"{i}" + "x" * 1000 for i in range(300)]})
    # parse_json > 1000 list items
    with pytest.raises(transform.TransformError):
        transform.evaluate_step({"sets": {"r": "parse_json(s)"}}, {"r": kinds.JSON}, {"s": json.dumps(list(range(1500)))})
    # parse_json NaN/Infinity rejected
    for bad in ("NaN", "Infinity", "-Infinity"):
        with pytest.raises(transform.TransformError):
            transform.evaluate_step({"sets": {"r": "parse_json(s)"}}, {"r": kinds.JSON}, {"s": bad})
    # Huge integer OverflowError in parser and evaluator
    with pytest.raises(transform.TransformCompileError):
        transform.parse_expression("9" * 400)
    with pytest.raises(transform.TransformError):
        transform.evaluate_step({"sets": {"r": "a * b"}}, {"r": kinds.NUMBER}, {"a": 10**200, "b": 10**200})
    # Huge timedelta OverflowError
    with pytest.raises(transform.TransformError):
        transform.evaluate_step({"sets": {"r": "add_days(t, 1000000000000000)"}}, {"r": kinds.TIME}, {"t": "2026-01-01T00:00:00+00:00"})
    # slice / round strict type validation
    with pytest.raises(transform.TransformError):
        transform.evaluate_step({"sets": {"r": "slice('abc', true, 2)"}}, {"r": kinds.TEXT}, {})
    with pytest.raises(transform.TransformError):
        transform.evaluate_step({"sets": {"r": "round(1.5, true)"}}, {"r": kinds.NUMBER}, {})


def test_review_compare_warnings_and_again_inner_when(world, db, outside_system, monkeypatch):
    from services.workflow_engine.compare.cases import Paths
    from services.workflow_engine.compare.warnings import of_a_new_one

    unapproved_src = _make_flow(
        "{repo: text, pull: number}",
        """  - id: ship
    title: Ship loop
    repeat:
      max_attempts: 2
      body:
        - {id: do-merge, title: Merge, check: test.merge, with: {repo: "${repo}", number: "${pull}"}, without_approval: true}""",
    )
    body = parse(unapproved_src, CATALOGUE).body
    warns = of_a_new_one(Paths(body, CATALOGUE))
    assert any("nobody has to approve" in w for w in warns)

    # again._sources must include outer looks=True check referenced by an INNER step's when:
    async def read_flag(call):
        return {"ok": True}

    flag_spec = CheckSpec(takes={"repo": "text"}, gives={"ok": "yes/no"})
    monkeypatch.setitem(catalogue._CHECKS, "test.flag", Check(flag_spec, "Flag", "Read flag", read_flag, looks=True))

    inner_when_src = _make_flow(
        "{repo: text, pull: number}",
        """  - {id: flag, title: Read flag, check: test.flag, with: {repo: "${repo}"}}
  - {id: approve, title: Approve, after: [flag], approval: [{from: [role:admin]}]}
  - id: ship
    title: Ship loop
    after: [approve]
    repeat:
      max_attempts: 2
      body:
        - {id: do-merge, title: Merge, when: {fact: flag.ok, eq: true}, check: test.merge, with: {repo: "${repo}", number: "${pull}"}}""",
        name="prd324-inner-when",
    )
    found = store.create(db, world.id, inner_when_src, saved_by=world.people["admin"])
    store.let_run(db, world.id, found.definition_id, 1, world.people["admin2"])
    db.commit()
    run = start.start(db, world.id, found.definition_id, {"repo": "acme/app", "pull": 9}, start.Starter(world.people["admin"], "admin"))
    db.commit()
    _drive(db, run.id, world)
    moving = move.hold(db, run.id)
    moving.write("ship@1:do-merge", rule=["ok: yes"])
    assert "flag" in again._sources(moving, moving.step("ship@1:do-merge"), [])
    db.rollback()


def test_cold_import_repeat_and_examples_without_circular_import():
    """Importing ``examples`` or ``repeat`` in a fresh interpreter must not cycle with ``format``."""
    import os
    import pathlib
    import subprocess
    import sys

    from services.workflow_engine import repeat
    from services.workflow_engine.format import kinds, spec

    assert repeat.BUILTIN_GIVES == {
        "attempts": kinds.NUMBER,
        "succeeded": kinds.YES_NO,
        "last_error": kinds.TEXT,
    }
    assert repeat.BUILTIN_GIVES is spec.REPEAT_BUILTIN_GIVES

    orchestrator_dir = str(pathlib.Path(__file__).resolve().parents[1])
    existing_pp = os.environ.get("PYTHONPATH", "")
    py_path = f"{orchestrator_dir}{os.pathsep}{existing_pp}" if existing_pp else orchestrator_dir
    env = {**os.environ, "PYTHONPATH": py_path}
    for snippet in (
        "from services.workflow_engine import examples; assert len(examples.offered()) >= 5",
        "from services.workflow_engine import repeat; assert repeat.MAX_ATTEMPTS == 10",
        "from services.workflow_engine import format; assert callable(format.parse)",
    ):
        proc = subprocess.run(
            [sys.executable, "-c", snippet],
            cwd=orchestrator_dir,
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
        )
        assert proc.returncode == 0, f"Cold import failed for {snippet!r}: {proc.stderr}"
