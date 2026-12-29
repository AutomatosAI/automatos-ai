"""PRD-324 Wave 1 tests: deterministic ``transform``, extended ``when:`` + Thompson NFA, bounded ``repeat``, picture/views/guide."""
from __future__ import annotations

import json
import time

import pytest

from core import editions
from core.models.orchestration import OrchestrationTask
from core.models.workflow_definitions import FAILED, FINISHED, PAUSED, WorkflowRun
from services.workflow_engine import again, changed, guide, journal, move, outside, start, store, views
from services.workflow_engine.approval_independence import (
    SENSITIVITY_DESTRUCTIVE,
    SENSITIVITY_PRODUCTION,
    classify_step_sensitivity,
    is_org_locked,
)
from services.workflow_engine.checks import CATALOGUE, catalogue
from services.workflow_engine.checks.base import Check
from services.workflow_engine.compare import compare, follow
from services.workflow_engine.format import BadWorkflow, CheckSpec, kinds, parse, rules, safe_regex, transform
from services.workflow_engine.format.edit import editable
from services.workflow_engine.format.graph import changes
from services.workflow_engine.picture import draw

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

def test_transform_five_commerce_and_ops_scenarios():
    # 1. Shopify order totals & line-item filter
    shopify_order = {
        "order_number": 1042,
        "currency": "usd",
        "total_price": "195.50",
        "total_tax": "15.50",
        "customer": {"email": "buyer@example.com", "name": "Ada"},
        "line_items": [
            {"sku": "SKU-100", "price": "50.00", "quantity": 2, "requires_shipping": True},
            {"sku": "DIG-200", "price": "80.00", "quantity": 1, "requires_shipping": False},
        ],
    }
    src = _make_flow(
        "{order: json}",
        """  - id: shape-order
    title: Compute order totals
    transform:
      sets:
        subtotal: "sum(map(order.line_items, item => parse_number(item.price) * item.quantity))"
        tax_total: "round(parse_number(order.total_tax), 2)"
        grand_total: "round(sum(map(order.line_items, item => parse_number(item.price) * item.quantity)) + parse_number(order.total_tax), 2)"
        physical_skus: "pluck(filter(order.line_items, item => item.requires_shipping == true), 'sku')"
        item_count: "count(order.line_items)"
        is_high_value: "parse_number(order.total_price) >= 500"
        receipt_line: "concat('Order #', to_text(order.order_number), ' - ', upper(order.currency), ' ', format_number(parse_number(order.total_price), 2))"
    gives:
      subtotal: number
      tax_total: number
      grand_total: number
      physical_skus: {list_of: text}
      item_count: number
      is_high_value: yes/no
      receipt_line: text
  - id: sku-route
    title: SKU prefix and receipt summary
    after: [shape-order]
    transform:
      sets:
        first_sku: "first(shape-order.physical_skus)"
        is_physical_sku: "starts_with(first(shape-order.physical_skus), 'SKU-')"
        summary: "concat(coalesce(get(order.customer, 'name'), 'Guest'), ': ', to_text(shape-order.grand_total))"
        total_label: "if(shape-order.is_high_value, 'HIGH', 'STD')"
        has_dig: "contains(pluck(order.line_items, 'sku'), 'DIG-200')"
    gives:
      first_sku: text
      is_physical_sku: yes/no
      summary: text
      total_label: text
      has_dig: yes/no""",
    )
    body = parse(src, CATALOGUE).body
    assert not changes(body["steps"][0], CATALOGUE)
    sim = views.path(body, CATALOGUE, {"order": shopify_order})
    s1 = sim["transformed"]["shape-order"]
    assert s1["subtotal"] == 180.0
    assert s1["tax_total"] == 15.5
    assert s1["grand_total"] == 195.5
    assert s1["physical_skus"] == ["SKU-100"]
    assert s1["item_count"] == 2
    assert s1["is_high_value"] is False
    assert s1["receipt_line"] == "Order #1042 - USD 195.50"
    s2 = sim["transformed"]["sku-route"]
    assert s2["first_sku"] == "SKU-100"
    assert s2["is_physical_sku"] is True
    assert s2["summary"] == "Ada: 195.5"
    assert s2["total_label"] == "STD"
    assert s2["has_dig"] is True

    # 2. Alert label normalization + PR changed-files filter + time & object helpers
    ops_src = _make_flow(
        "{alert: json, files: {list_of: text}, started: time}",
        """  - id: normalize
    title: Normalize alert and PR files
    transform:
      sets:
        service: "lower(trim(replace(get(alert.labels, 'service', 'unknown'), '_', '-')))"
        label_keys: "sort_by(keys(alert.labels), k => k)"
        picked: "pick(alert.labels, ['service', 'env'])"
        omitted: "omit(alert.labels, ['noise'])"
        merged: "merge(alert.labels, {tier: 'core'})"
        api_files: "unique(filter(files, f => starts_with(f, 'api/') and ends_with(f, '.py')))"
        flat_tags: "flatten([['a', 'b'], ['c']])"
        joined_tags: "join(split('x,y,z', ','), '|')"
        deadline: "add_days(add_seconds(started, 60), 1)"
        elapsed: "diff_seconds(add_seconds(started, 120), started)"
        meta_json: "to_json({ok: to_bool('yes'), n: floor(3.9), c: ceil(3.1), a: abs(-5), lo: min(4, 2), hi: max(4, 2)})"
        parsed_ok: "get(parse_json('{\\"ok\\":true}'), 'ok') == true"
        is_obj: "is_type(alert.labels, 'object')"
        n_files: "len(files)"
    gives:
      service: text
      label_keys: {list_of: text}
      picked: json
      omitted: json
      merged: json
      api_files: {list_of: text}
      flat_tags: {list_of: text}
      joined_tags: text
      deadline: time
      elapsed: number
      meta_json: text
      parsed_ok: yes/no
      is_obj: yes/no
      n_files: number""",
    )
    ops_body = parse(ops_src, CATALOGUE).body
    ops_sim = views.path(
        ops_body,
        CATALOGUE,
        {
            "alert": {"labels": {"service": "  Billing_API ", "env": "prod", "noise": "1"}},
            "files": ["api/a.py", "api/a.py", "docs/readme.md", "api/b.ts"],
            "started": "2026-12-29T10:00:00+00:00",
        },
    )
    out = ops_sim["transformed"]["normalize"]
    assert out["service"] == "billing-api"
    assert out["label_keys"] == ["env", "noise", "service"]
    assert out["picked"] == {"service": "  Billing_API ", "env": "prod"}
    assert out["omitted"] == {"service": "  Billing_API ", "env": "prod"}
    assert out["merged"]["tier"] == "core"
    assert out["api_files"] == ["api/a.py"]
    assert out["flat_tags"] == ["a", "b", "c"]
    assert out["joined_tags"] == "x|y|z"
    assert out["elapsed"] == 120.0
    assert out["deadline"].startswith("2026-12-30T10:01:00")
    assert out["parsed_ok"] is True
    assert out["is_obj"] is True
    assert out["n_files"] == 4
    assert json.loads(out["meta_json"]) == {"ok": True, "n": 3, "c": 4, "a": 5, "lo": 2, "hi": 4}


@pytest.mark.parametrize("facts, expr, gives", [
    ("{a: text, b: number}", "a + b", "{out: number}"),
    ("{a: text}", "filter(a, x => x == 'a')", "{out: {list_of: text}}"),
    ("{flag: yes/no}", "if(flag, 'yes', 1)", "{out: text}"),
    ("{n: number}", "parse_number(n)", "{out: number}"),
    ("{xs: {list_of: text}}", "count(xs)", "{out: text}"),
    ("{payload: json}", "payload", "{out: text}"),
    ("{n: number}", "format_number(n, 21)", "{out: text}"),
    ("{n: number}", "format_number(n, -1)", "{out: text}"),
    ("{obj: json}", "obj._secret", "{out: text}"),
    ("{s: text}", "getattr(s, 'upper')", "{out: text}"),
    ("{s: text}", "eval('1+1')", "{out: number}"),
])
def test_transform_static_type_and_safety_rejections(facts, expr, gives):
    src = _make_flow(
        facts,
        f'  - {{id: bad, title: Bad, transform: {{sets: {{out: "{expr}"}}}}, gives: {gives}}}',
    )
    with pytest.raises(BadWorkflow):
        parse(src, CATALOGUE)


def test_json_fact_cannot_feed_governed_check_input(outside_system):
    src = _make_flow(
        "{payload: json, pull: number}",
        '  - {id: m, title: Merge, check: test.merge, with: {repo: "${payload}", number: "${pull}"}, without_approval: true}',
    )
    with pytest.raises(BadWorkflow):
        parse(src, CATALOGUE)


def test_transform_dos_caps_under_10ms():
    # Source length > 2048
    t0 = time.perf_counter()
    with pytest.raises(transform.TransformCompileError):
        transform.parse_expression("1" + " + 1" * 600)
    assert (time.perf_counter() - t0) < 0.01

    # Depth > 16
    t0 = time.perf_counter()
    with pytest.raises(transform.TransformCompileError):
        transform.parse_expression("(" * 25 + "1" + ")" * 25)
    assert (time.perf_counter() - t0) < 0.01

    # 50-level nested JSON payload
    nested: object = "leaf"
    for _ in range(50):
        nested = {"a": nested}
    t0 = time.perf_counter()
    with pytest.raises(transform.TransformError):
        transform.evaluate_step({"sets": {"x": "p"}}, {"x": kinds.JSON}, {"p": nested})
    assert (time.perf_counter() - t0) < 0.01

    # String > 64 KiB (concat & replace)
    big = "a" * (40 * 1024)
    t0 = time.perf_counter()
    with pytest.raises(transform.TransformError):
        transform.evaluate_step({"sets": {"s": "concat(a, a)"}}, {"s": kinds.TEXT}, {"a": big})
    assert (time.perf_counter() - t0) < 0.01
    with pytest.raises(transform.TransformError):
        transform.evaluate_step({"sets": {"s": "replace(a, 'x', b)"}}, {"s": kinds.TEXT}, {"a": "x" * 1000, "b": "y" * 100})

    # List > 1000 elements across list producers
    huge = list(range(1001))
    t0 = time.perf_counter()
    with pytest.raises(transform.TransformError):
        transform.evaluate_step({"sets": {"s": "sum(xs)"}}, {"s": kinds.NUMBER}, {"xs": huge})
    assert (time.perf_counter() - t0) < 0.01
    with pytest.raises(transform.TransformError):
        transform.evaluate_step({"sets": {"s": "split(a, ',')"}}, {"s": {kinds.LIST_OF: kinds.TEXT}}, {"a": ",".join(["x"] * 1005)})
    with pytest.raises(transform.TransformError):
        transform.evaluate_step({"sets": {"s": "flatten(xs)"}}, {"s": kinds.JSON}, {"xs": [list(range(600)), list(range(600))]})

    # Object > 1000 keys
    with pytest.raises(transform.TransformError):
        transform.evaluate_step(
            {"sets": {"o": "merge(a, b)"}},
            {"o": kinds.JSON},
            {"a": {f"k{i}": i for i in range(600)}, "b": {f"m{i}": i for i in range(600)}},
        )

    # Eval ops > 10,000
    with pytest.raises(transform.TransformError):
        transform.evaluate_step(
            {"sets": {"r": "map(xs, x => map(ys, y => x + y))"}},
            {"r": kinds.JSON},
            {"xs": list(range(120)), "ys": list(range(120))},
        )

    # Output > 256 KiB
    chunk = "z" * 50_000
    with pytest.raises(transform.TransformError):
        transform.evaluate_step(
            {"sets": {f"s{i}": f"c{i}" for i in range(6)}},
            {f"s{i}": kinds.TEXT for i in range(6)},
            {f"c{i}": chunk for i in range(6)},
        )

    # Division by zero
    with pytest.raises(transform.TransformError):
        transform.evaluate_step({"sets": {"r": "10 / 0"}}, {"r": kinds.NUMBER}, {})


# =================================================================================================
# US-102: Extended `when:` operators + Thompson NFA `matches`
# =================================================================================================

def test_extended_when_operators_and_consumers():
    src = _make_flow(
        "{sku: text, tags: {list_of: text}, n: number, flag: yes/no, raw: json}",
        """  - {id: a, title: Eq, when: {fact: flag, eq: true}, tell: [role:viewer], says: yes}
  - {id: b, title: Neq, when: {fact: n, neq: 5}, tell: [role:viewer], says: neq}
  - {id: c, title: ContainsStr, when: {fact: sku, contains: PRO}, tell: [role:viewer], says: c}
  - {id: d, title: NotContainsList, when: {fact: tags, not_contains: blocked}, tell: [role:viewer], says: d}
  - {id: e, title: Starts, when: {fact: sku, starts_with: "SKU-"}, tell: [role:viewer], says: e}
  - {id: f, title: Ends, when: {fact: sku, ends_with: "-PRO"}, tell: [role:viewer], says: f}
  - {id: g, title: Matches, when: {fact: sku, matches: "^SKU-[0-9]+-PRO$"}, tell: [role:viewer], says: g}
  - {id: h, title: IsType, when: {fact: raw, is_type: object}, tell: [role:viewer], says: h}""",
    )
    body = parse(src, CATALOGUE).body
    # Rules hold check (strict bool != int)
    assert rules.holds({"fact": "x", "eq": 1}, lambda _: 1.0) is True
    assert rules.holds({"fact": "x", "eq": 1}, lambda _: True) is False
    assert rules.holds({"fact": "x", "neq": 1}, lambda _: True) is True

    # Picture Say._rule & editable & compare.follow
    pic = draw(body, CATALOGUE)
    lines = {c["id"]: " ".join(p.get("text") or p.get("fact", "") for line in c["lines"] for p in line["parts"]) for c in pic["cards"]}
    assert "matches pattern" in lines["g"]
    assert "starts with" in lines["e"]
    assert "ends with" in lines["f"]
    assert "is of type" in lines["h"]
    assert "does not contain" in lines["d"]
    assert editable(body)["g"]
    _, _, ran = follow(body, CATALOGUE, {"sku": "SKU-42-PRO", "tags": ["vip"], "n": 1, "flag": True, "raw": {"k": 1}})
    assert ran == {"a", "b", "c", "d", "e", "f", "g", "h"}
    assert compare(body, body, CATALOGUE)["changes"] == []


@pytest.mark.parametrize("pattern", [
    "(a+)+$",
    "([a-zA-Z]+)*$",
    r"(a)\1",
    "(?=foo)bar",
    "(?<=a)b",
    "a" * 65,
    "a{60}a{60}a{20}",
])
def test_safe_regex_rejects_redos_and_unsupported_patterns_fast(pattern):
    t0 = time.perf_counter()
    with pytest.raises(safe_regex.UnsafePatternError):
        safe_regex.compile_pattern(pattern)
    assert (time.perf_counter() - t0) < 0.01


def test_safe_regex_thompson_nfa_linear_and_fail_closed():
    t0 = time.perf_counter()
    pat = safe_regex.compile_pattern("(a|aa)+b")
    assert pat.matches("a" * 510 + "b") is True
    assert pat.matches("a" * 511) is False
    assert (time.perf_counter() - t0) < 0.01

    with pytest.raises(safe_regex.RegexLimitError):
        pat.matches("a" * 513)


@pytest.mark.parametrize("facts, rule", [
    ("{n: number}", "{fact: n, starts_with: '1'}"),
    ("{n: number}", "{fact: n, matches: '^1$'}"),
    ("{s: text}", "{fact: s, is_type: bogus}"),
    ("{j: json}", "{fact: j, eq: 'x'}"),
    ("{s: text}", "{fact: s, matches: '(a+)+$'}"),
])
def test_rules_check_rejects_invalid_extended_ops(facts, rule):
    src = _make_flow(facts, f"  - {{id: a, title: A, when: {rule}, tell: [role:viewer], says: ok}}")
    with pytest.raises(BadWorkflow):
        parse(src, CATALOGUE)


# =================================================================================================
# US-103: Bounded `repeat` loops (real Postgres)
# =================================================================================================

def test_repeat_static_refusals(outside_system):
    # Nested repeat
    nested = _make_flow(
        "{repo: text}",
        """  - id: outer
    title: Outer loop
    repeat:
      max_attempts: 2
      body:
        - id: inner
          title: Inner loop
          repeat:
            max_attempts: 2
            body:
              - {id: leaf, title: Leaf, tell: [role:viewer], says: hi}""",
    )
    with pytest.raises(BadWorkflow, match="nested repeat"):
        parse(nested, CATALOGUE)

    # Inner approval
    inner_app = _make_flow(
        "{repo: text}",
        """  - id: outer
    title: Outer loop
    repeat:
      max_attempts: 2
      body:
        - {id: gate, title: Gate, approval: [{from: [role:admin]}]}""",
    )
    with pytest.raises(BadWorkflow, match="approval"):
        parse(inner_app, CATALOGUE)

    # Unapproved mutating inner step
    unapproved = _make_flow(
        "{repo: text, pull: number}",
        """  - id: outer
    title: Outer loop
    repeat:
      max_attempts: 2
      body:
        - {id: do-merge, title: Merge, check: test.merge, with: {repo: "${repo}", number: "${pull}"}}""",
    )
    with pytest.raises(BadWorkflow, match="no approval"):
        parse(unapproved, CATALOGUE)

    # Collision with fact / RESERVED / outer step id
    collides = _make_flow(
        "{repo: text}",
        """  - {id: first, title: First, tell: [role:viewer], says: hi}
  - id: outer
    title: Outer
    after: [first]
    repeat:
      max_attempts: 2
      body:
        - {id: repo, title: Bad, tell: [role:viewer], says: hi}""",
    )
    with pytest.raises(BadWorkflow, match="collides"):
        parse(collides, CATALOGUE)

    # Export without default when on_exhausted: continue
    bad_export = _make_flow(
        "{repo: text}",
        """  - id: outer
    title: Outer
    repeat:
      max_attempts: 2
      on_exhausted: continue
      export:
        note: draft.summary
      body:
        - {id: draft, title: Draft, agent: Reviewer, does: Work, gives: {summary: text}}""",
    )
    with pytest.raises(BadWorkflow, match="default"):
        parse(bad_export, CATALOGUE)


def test_repeat_sensitivity_recursion_and_org_lock(outside_system):
    src = _make_flow(
        "{repo: text, pull: number}",
        """  - {id: approve, title: Approve change, approval: [{from: [role:admin]}]}
  - id: ship-loop
    title: Retry ship
    after: [approve]
    repeat:
      max_attempts: 2
      body:
        - {id: prod-deploy, title: Destroy old prod release, check: test.merge, with: {repo: "${repo}", number: "${pull}"}}""",
    )
    body = parse(src, CATALOGUE).body
    assert changes(body["steps"][1], CATALOGUE) is True
    tier = classify_step_sensitivity(body, body["steps"][0], CATALOGUE)
    assert tier in (SENSITIVITY_PRODUCTION, SENSITIVITY_DESTRUCTIVE)
    assert is_org_locked(tier, editions.LOCK_PRODUCTION_AND_SENSITIVE) is True


def test_repeat_fail_retry_pass_and_exhaustion_on_postgres(world, db, outside_system, monkeypatch):
    calls = {"n": 0}

    async def flaky_read(call):
        calls["n"] += 1
        passed = calls["n"] >= 3
        return {"passed": passed, "note": f"try-{call.inputs['attempt']}"}

    spec = CheckSpec(takes={"attempt": "number", "prev": "text"}, gives={"passed": "yes/no", "note": "text"})
    monkeypatch.setitem(catalogue._CHECKS, "test.flaky", Check(spec, "Flaky check", "Run flaky", flaky_read))

    src = _make_flow(
        "{repo: text}",
        """  - id: fix-loop
    title: Fix and verify
    repeat:
      max_attempts: 3
      until: {fact: run-tests.passed, eq: true}
      export:
        final_note: {from: run-tests.note, default: "none"}
      body:
        - id: run-tests
          title: Run checks
          check: test.flaky
          with:
            attempt: "${attempt}"
            prev: "${previous_error}" """,
    )
    found = store.create(db, world.id, src, saved_by=world.people["admin"])
    db.commit()
    run = start.start(db, world.id, found.definition_id, {"repo": "acme/app"}, start.Starter(world.people["admin"], "admin"))
    db.commit()

    _drive(db, run.id, world)
    db.expire_all()
    run = db.get(WorkflowRun, run.id)
    assert run.state == FINISHED, run.outcome
    gave = journal.entry(run, "fix-loop")["gave"]
    assert gave == {"attempts": 3, "succeeded": True, "last_error": "", "final_note": "try-3"}
    assert journal.entry(run, "fix-loop@2:run-tests")["last_call"]["inputs"]["prev"] == "passed: no"

    # Run view exposes repeat attempt history
    view = views.run(db, world.id, run.id, world.people["admin"])
    rep_view = view["steps"]["fix-loop"]["repeat"]
    assert rep_view["attempt"] == 3 and rep_view["max_attempts"] == 3
    assert [a["state"] for a in rep_view["attempts"]] == ["failed", "failed", "done"]

    # Exhaustion with on_exhausted: continue
    calls["n"] = -10
    cont_src = src.replace("max_attempts: 3", "max_attempts: 2\n      on_exhausted: continue")
    found2 = store.create(db, world.id, cont_src.replace("name: prd324-test", "name: prd324-cont"), saved_by=world.people["admin"])
    db.commit()
    run2 = start.start(db, world.id, found2.definition_id, {"repo": "acme/app"}, start.Starter(world.people["admin"], "admin"))
    db.commit()
    _drive(db, run2.id, world)
    db.expire_all()
    run2 = db.get(WorkflowRun, run2.id)
    assert run2.state == FINISHED
    assert journal.entry(run2, "fix-loop")["gave"]["succeeded"] is False
    assert journal.entry(run2, "fix-loop")["gave"]["final_note"] == "none"

    # Exhaustion with on_exhausted: fail
    calls["n"] = -10
    fail_src = src.replace("name: prd324-test", "name: prd324-fail").replace("max_attempts: 3", "max_attempts: 2\n      on_exhausted: fail")
    found3 = store.create(db, world.id, fail_src, saved_by=world.people["admin"])
    db.commit()
    run3 = start.start(db, world.id, found3.definition_id, {"repo": "acme/app"}, start.Starter(world.people["admin"], "admin"))
    db.commit()
    _drive(db, run3.id, world)
    db.expire_all()
    run3 = db.get(WorkflowRun, run3.id)
    assert run3.state == FAILED


def test_repeat_mid_loop_crash_resume_and_no_replay(world, db, outside_system, monkeypatch):
    seen = []

    async def step_a(call):
        seen.append(("a", call.inputs["attempt"]))
        return {"ok": True}

    async def step_b(call):
        seen.append(("b", call.inputs["attempt"]))
        return {"ok": True}

    spec = CheckSpec(takes={"attempt": "number"}, gives={"ok": "yes/no"})
    monkeypatch.setitem(catalogue._CHECKS, "test.step_a", Check(spec, "Step A", "Run A", step_a))
    monkeypatch.setitem(catalogue._CHECKS, "test.step_b", Check(spec, "Step B", "Run B", step_b))

    src = _make_flow(
        "{repo: text}",
        """  - id: loop
    title: Two step loop
    repeat:
      max_attempts: 2
      until: {fact: sb.ok, eq: true}
      body:
        - {id: sa, title: A, check: test.step_a, with: {attempt: "${attempt}"}}
        - {id: sb, title: B, after: [sa], check: test.step_b, with: {attempt: "${attempt}"}}""",
        name="prd324-resume",
    )
    found = store.create(db, world.id, src, saved_by=world.people["admin"])
    db.commit()
    run = start.start(db, world.id, found.definition_id, {"repo": "acme/app"}, start.Starter(world.people["admin"], "admin"))
    db.commit()

    # Step 1 claims sa, records it, then simulate crash before sb runs
    moved = move.advance(db, run.id)
    assert len(moved.claims) == 1
    next_moved = world.make(moved.claims[0])

    # Resume from DB state -> must NOT replay sa, must run sb directly
    claims = list(next_moved.claims)
    while claims:
        claims += world.make(claims.pop(0)).claims
    assert seen == [("a", 1), ("b", 1)]
    db.expire_all()
    assert db.get(WorkflowRun, run.id).state == FINISHED


def test_repeat_again_reread_blocks_mutating_inner_step_and_finops_pause(world, db, outside_system, monkeypatch):
    status = {"ci": "passed"}

    async def read_ci(call):
        return {"state": status["ci"]}

    ci_spec = CheckSpec(takes={"repo": "text"}, gives={"state": "text"})
    monkeypatch.setitem(catalogue._CHECKS, "test.ci", Check(ci_spec, "CI status", "Read CI", read_ci, looks=True))

    src = _make_flow(
        "{repo: text, pull: number}",
        """  - {id: ci, title: Check CI, check: test.ci, with: {repo: "${repo}"}}
  - {id: approve, title: Approve, after: [ci], when: {fact: ci.state, eq: passed}, approval: [{from: [role:admin]}]}
  - id: ship
    title: Ship in loop
    after: [approve]
    repeat:
      max_attempts: 2
      body:
        - {id: do-merge, title: Merge PR, check: test.merge, with: {repo: "${repo}", number: "${pull}"}}""",
        name="prd324-again",
    )
    found = store.create(db, world.id, src, saved_by=world.people["admin"])
    store.let_run(db, world.id, found.definition_id, 1, world.people["admin2"])
    db.commit()
    run = start.start(db, world.id, found.definition_id, {"repo": "acme/app", "pull": 7}, start.Starter(world.people["admin"], "admin"))
    db.commit()
    _drive(db, run.id, world)

    # Flip CI status before the mutating inner step runs; verify again._sources finds outer `ci`
    status["ci"] = "failed"
    db.expire_all()
    run = db.get(WorkflowRun, run.id)
    moving = move.hold(db, run.id)
    inner_step = moving.step("ship@1:do-merge")
    assert "ci" in again._sources(moving, inner_step, [])
    db.rollback()

    # FinOps budget pause halts repeat cleanly mid-loop
    agent_src = _make_flow(
        "{repo: text}",
        """  - id: agent-loop
    title: Agent retry loop
    repeat:
      max_attempts: 2
      body:
        - {id: draft, title: Draft, agent: Reviewer, does: "Attempt ${attempt}", gives: {note: text}}""",
        name="prd324-budget",
    )
    found_a = store.create(db, world.id, agent_src, saved_by=world.people["admin"])
    db.commit()
    run_a = start.start(db, world.id, found_a.definition_id, {"repo": "acme/app"}, start.Starter(world.people["admin"], "admin"))
    db.commit()
    monkeypatch.setattr(move, "limit_reached", lambda _db, _ws: "monthly cap hit")
    move.advance(db, run_a.id)
    db.expire_all()
    assert db.get(WorkflowRun, run_a.id).state == PAUSED
    assert db.query(OrchestrationTask).filter_by(run_id=db.get(WorkflowRun, run_a.id).mission_id).count() == 0


def test_repeat_for_each_inside_body_and_changed_listed(world, db, outside_system, monkeypatch):
    async def echo(call):
        return {"out": call.inputs["x"]}

    spec = CheckSpec(takes={"x": "text"}, gives={"out": "text"})
    monkeypatch.setitem(catalogue._CHECKS, "test.echo", Check(spec, "Echo", "Echo {x}", echo))

    src = _make_flow(
        "{items: {list_of: text}}",
        """  - id: loop
    title: Loop with for_each
    repeat:
      max_attempts: 2
      body:
        - {id: fan, title: Fan out, check: test.echo, for_each: "${items}", with: {x: "${item}"}}""",
        name="prd324-foreach",
    )
    found = store.create(db, world.id, src, saved_by=world.people["admin"])
    db.commit()
    run = start.start(db, world.id, found.definition_id, {"items": ["a", "b"]}, start.Starter(world.people["admin"], "admin"))
    db.commit()
    _drive(db, run.id, world)
    db.expire_all()
    run = db.get(WorkflowRun, run.id)
    assert run.state == FINISHED, run.outcome
    assert journal.entry(run, "loop@1:fan")["gave"]["done"] == 2

    # changed.listed & outside.settle handle repeat keys without errors
    moving = move.hold(db, run.id)
    assert changed.listed(moving) == []
    outside.settle(moving)
    db.rollback()


# =================================================================================================
# US-104: Guide fits within 2 Auto tool responses and contains no '@'
# =================================================================================================

def test_guide_documents_new_primitives_and_stays_bounded(world, db):
    text = guide.guide(db, world.id)
    assert len(text) <= 15_000
    assert "@" not in text
    assert "`transform`" in text
    assert "`repeat`" in text
    assert "`matches`" in text
    assert "`is_type`" in text


# =================================================================================================
# Adversarial review regression tests (AppSec + SRE blockers)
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
