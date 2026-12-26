"""PRD-321 Wave 3A Neon Adversarial Review Pass 1 hardening regressions (Findings #1-#5 + Polish)."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec, ed25519, rsa

from api import pdlc_apps as pdlc_apps_api_mod
from config import config
from core.models.pdlc_apps import (
    PDLC_LEVEL_CHECKABLE,
    PROVENANCE_MODE_GITHUB_ATTESTATIONS,
    PdlcApp,
)
from core.models.sandbox_sessions import OWNER_KIND_APP_BASELINE
from services.pdlc import alert_rules as alert_rules_mod
from services.pdlc import build_provenance as bp_mod
from services.pdlc.alert_rules import (
    _ALERT_RULES_SANDBOX_SCRIPT,
    ALERT_OUTCOME_PASSED,
    execute_alert_rules_check,
)
from services.pdlc.build_provenance import (
    GITHUB_OIDC_ISSUER,
    MAX_ATTESTATION_BUNDLES,
    MAX_DSSE_PAYLOAD_BYTES,
    MAX_DSSE_SIGNATURES,
    ProvenanceVerificationError,
    validate_cosign_public_key_pem,
    verify_app_build_provenance,
    verify_dsse_with_public_key,
    verify_in_toto_provenance,
    verify_sigstore_bundle,
)
from services.sandbox.manager import SandboxManager
from services.workflow_engine.checks import CATALOGUE
from services.workflow_engine.checks.base import Call, NoAnswer
from tests.test_prd321_w3a_alert_rules_and_migration import (
    COMMIT_SHA as ALERT_COMMIT_SHA,
    _FakeAlertDriver,
    _apps_client,
    _run_embedded_script,
    _seed_ws_users,
)
from tests.test_prd321_w3a_build_provenance import (
    COMMIT_SHA,
    DIGEST,
    DIGEST_HEX,
    OTHER_SHA,
    REPO,
    WORKFLOW_PATH,
    WORKFLOW_URI,
    _build_test_pki,
    _make_sigstore_bundle,
    _make_slsa_v1_payload,
    _seed_provenance_app,
    _sign_dsse,
)


def test_finding1_no_answer_from_github_fails_closed(db_session, monkeypatch):
    monkeypatch.setattr(bp_mod, "SessionLocal", lambda: db_session)
    monkeypatch.setattr(db_session, "close", lambda: None)
    ws, app = _seed_provenance_app(db_session, mode=PROVENANCE_MODE_GITHUB_ATTESTATIONS)

    @asynccontextmanager
    async def failing_reading(_ws_id):
        async def ask(_action: str, _params: dict):
            raise NoAnswer("HTTP 404 Not Found")

        yield ask

    monkeypatch.setattr(bp_mod.github, "reading", failing_reading)
    with pytest.raises(ProvenanceVerificationError, match="Could not fetch GitHub attestations"):
        asyncio.run(verify_app_build_provenance(ws.id, app_ref=str(app.id), commit=COMMIT_SHA, digest=DIGEST))

    chk = CATALOGUE["app.verified-build"]
    ans = asyncio.run(
        chk.do(Call(ws.id, uuid4(), "verify-build", {"app": str(app.id), "commit": COMMIT_SHA, "digest": DIGEST}, None))
    )
    assert ans["verified"] is False and "404" in ans["why"]


def test_finding2_x509_rfc5280_oid_timestamp_and_key_strength_hardening():
    t0 = datetime(2026, 12, 26, 12, 0, 0, tzinfo=timezone.utc)
    payload = _make_slsa_v1_payload()

    # Missing Code Signing EKU rejected
    r, i, leaf, key = _build_test_pki(include_code_signing_eku=False, now=t0)
    with pytest.raises(ProvenanceVerificationError, match="Code Signing"):
        verify_sigstore_bundle(_make_sigstore_bundle(payload, leaf, key), expected_repo=REPO, trusted_root_pems=[r], intermediate_pems=[i])

    # Leaf KeyUsage digital_signature=False rejected
    r, i, leaf, key = _build_test_pki(leaf_digital_signature=False, now=t0)
    with pytest.raises(ProvenanceVerificationError, match="digitalSignature"):
        verify_sigstore_bundle(_make_sigstore_bundle(payload, leaf, key), expected_repo=REPO, trusted_root_pems=[r], intermediate_pems=[i])

    # CA KeyUsage key_cert_sign=False rejected
    r, i, leaf, key = _build_test_pki(ca_key_cert_sign=False, now=t0)
    with pytest.raises(ProvenanceVerificationError, match="trusted Fulcio root"):
        verify_sigstore_bundle(_make_sigstore_bundle(payload, leaf, key), expected_repo=REPO, trusted_root_pems=[r], intermediate_pems=[i])

    # Root path_length=0 cannot authorize an intermediate CA (depth=1 > path_length=0)
    r, i, leaf, key = _build_test_pki(root_path_length=0, now=t0)
    with pytest.raises(ProvenanceVerificationError, match="trusted Fulcio root"):
        verify_sigstore_bundle(_make_sigstore_bundle(payload, leaf, key), expected_repo=REPO, trusted_root_pems=[r], intermediate_pems=[i])

    # Unrecognized critical extension rejected
    r, i, leaf, key = _build_test_pki(extra_critical_oid="1.2.840.113549.1.9.99", now=t0)
    with pytest.raises(ProvenanceVerificationError, match="unrecognized critical"):
        verify_sigstore_bundle(_make_sigstore_bundle(payload, leaf, key), expected_repo=REPO, trusted_root_pems=[r], intermediate_pems=[i])

    # Untimestamped leaf cert > 1 hour rejected
    r, i, leaf, key = _build_test_pki(leaf_lifetime=timedelta(hours=2), now=t0)
    with pytest.raises(ProvenanceVerificationError, match="1 hour Fulcio"):
        verify_sigstore_bundle(_make_sigstore_bundle(payload, leaf, key), expected_repo=REPO, trusted_root_pems=[r], intermediate_pems=[i])

    # Malformed / non-positive tlogEntries fails closed (no silent fallback)
    r, i, leaf, key = _build_test_pki(now=t0)
    for bad_tlog in ("not-a-list", [{"integratedTime": 0}], [{"integratedTime": -5}], [{"missing": True}]):
        bad_b = _make_sigstore_bundle(payload, leaf, key)
        bad_b["verificationMaterial"]["tlogEntries"] = bad_tlog
        with pytest.raises(ProvenanceVerificationError):
            verify_sigstore_bundle(bad_b, expected_repo=REPO, trusted_root_pems=[r], intermediate_pems=[i])

    # Non-DER V2 OID (.1.8 raw bytes without 0x0C tag) fails closed
    r, i, leaf, key = _build_test_pki(raw_v2_issuer_bytes=GITHUB_OIDC_ISSUER.encode("utf-8"), now=t0)
    with pytest.raises(ProvenanceVerificationError, match="DER UTF8String"):
        verify_sigstore_bundle(_make_sigstore_bundle(payload, leaf, key), expected_repo=REPO, trusted_root_pems=[r], intermediate_pems=[i])

    # V2 issuer present with wrong value + V1 issuer valid -> NO fallback to V1
    r, i, leaf, key = _build_test_pki(issuer_url="https://evil.oidc", also_add_v1_issuer=GITHUB_OIDC_ISSUER, now=t0)
    with pytest.raises(ProvenanceVerificationError, match="Untrusted OIDC issuer"):
        verify_sigstore_bundle(_make_sigstore_bundle(payload, leaf, key), expected_repo=REPO, trusted_root_pems=[r], intermediate_pems=[i])

    # OID .1.9 (BUILD_SIGNER_URI) is authoritative even if SAN matches trusted workflow
    r, i, leaf, key = _build_test_pki(
        signer_uri=f"https://github.com/{REPO}/.github/workflows/evil.yml@refs/heads/main",
        san_uri=WORKFLOW_URI,
        now=t0,
    )
    with pytest.raises(ProvenanceVerificationError, match="trusted workflow"):
        verify_sigstore_bundle(
            _make_sigstore_bundle(payload, leaf, key),
            expected_repo=REPO, expected_workflow_ref=WORKFLOW_PATH, trusted_root_pems=[r], intermediate_pems=[i],
        )

    # Weak RSA (<2048) and non-NIST EC (secp256k1) rejected
    weak_rsa = rsa.generate_private_key(public_exponent=65537, key_size=1024).public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo,
    ).decode("utf-8")
    with pytest.raises(ProvenanceVerificationError, match="2048 bits"):
        validate_cosign_public_key_pem(weak_rsa)

    secp256k1_pub = ec.generate_private_key(ec.SECP256K1()).public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo,
    ).decode("utf-8")
    with pytest.raises(ProvenanceVerificationError, match="NIST P-256"):
        validate_cosign_public_key_pem(secp256k1_pub)


def test_finding3_dsse_caps_strict_slsa_and_anti_decoy_matching():
    priv = ed25519.Ed25519PrivateKey.generate()
    payload = _make_slsa_v1_payload()

    # Non-in-toto payloadType rejected
    bad_pt = _sign_dsse(payload, priv, payload_type="text/plain")
    with pytest.raises(ProvenanceVerificationError, match="Unsupported DSSE payloadType"):
        verify_dsse_with_public_key(bad_pt, priv.public_key())

    # Oversized payload (> 1 MiB) and > 16 signatures rejected
    big_env = _sign_dsse(b"x" * (MAX_DSSE_PAYLOAD_BYTES + 1), priv)
    with pytest.raises(ProvenanceVerificationError, match="maximum allowed size"):
        verify_dsse_with_public_key(big_env, priv.public_key())
    many_sigs = _sign_dsse(payload, priv)
    many_sigs["signatures"] = many_sigs["signatures"] * (MAX_DSSE_SIGNATURES + 1)
    with pytest.raises(ProvenanceVerificationError, match="maximum signature count"):
        verify_dsse_with_public_key(many_sigs, priv.public_key())

    # > 50 bundles rejected
    with pytest.raises(ProvenanceVerificationError, match="maximum allowed"):
        bp_mod._extract_candidate_bundles({"attestations": [{} for _ in range(MAX_ATTESTATION_BUNDLES + 1)]})

    # Unsupported predicateType rejected
    bad_pred = json.dumps({
        "_type": "https://in-toto.io/Statement/v1",
        "subject": [{"name": "app", "digest": {"sha256": DIGEST_HEX}}],
        "predicateType": "https://example.com/custom/v1",
        "predicate": {},
    }).encode("utf-8")
    with pytest.raises(ProvenanceVerificationError, match="Unsupported SLSA predicateType"):
        verify_in_toto_provenance(bad_pred, expected_digest=DIGEST, expected_repo=REPO, expected_commit=COMMIT_SHA)

    # SLSA v1 decoy: evil repo as primary dependency + target repo as secondary decoy -> REJECTED
    decoy_v1 = json.dumps({
        "_type": "https://in-toto.io/Statement/v1",
        "subject": [{"name": "app", "digest": {"sha256": DIGEST_HEX}}],
        "predicateType": "https://slsa.dev/provenance/v1",
        "predicate": {
            "buildDefinition": {
                "resolvedDependencies": [
                    {"uri": "git+https://github.com/evil/repo@refs/heads/main", "digest": {"gitCommit": OTHER_SHA}},
                    {"uri": f"git+https://github.com/{REPO}@refs/heads/main", "digest": {"gitCommit": COMMIT_SHA}},
                ]
            }
        },
    }).encode("utf-8")
    with pytest.raises(ProvenanceVerificationError, match="primary provenance source"):
        verify_in_toto_provenance(decoy_v1, expected_digest=DIGEST, expected_repo=REPO, expected_commit=COMMIT_SHA)

    # SLSA v1 smuggling via materials without resolvedDependencies -> REJECTED
    smuggled_v1 = json.dumps({
        "_type": "https://in-toto.io/Statement/v1",
        "subject": [{"name": "app", "digest": {"sha256": DIGEST_HEX}}],
        "predicateType": "https://slsa.dev/provenance/v1",
        "predicate": {
            "buildDefinition": {"resolvedDependencies": []},
            "materials": [{"uri": f"git+https://github.com/{REPO}", "digest": {"sha1": COMMIT_SHA}}],
        },
    }).encode("utf-8")
    with pytest.raises(ProvenanceVerificationError, match="missing source dependency"):
        verify_in_toto_provenance(smuggled_v1, expected_digest=DIGEST, expected_repo=REPO, expected_commit=COMMIT_SHA)

    # SLSA v1 workflow.repository mismatch -> REJECTED
    bad_wf_repo = json.loads(_make_slsa_v1_payload().decode("utf-8"))
    bad_wf_repo["predicate"]["buildDefinition"]["externalParameters"]["workflow"]["repository"] = "https://github.com/evil/repo"
    with pytest.raises(ProvenanceVerificationError, match="workflow repository"):
        verify_in_toto_provenance(json.dumps(bad_wf_repo).encode("utf-8"), expected_digest=DIGEST, expected_repo=REPO, expected_commit=COMMIT_SHA)

    # SLSA v1 conflicting commit for expected_repo -> REJECTED
    conflict_v1 = json.loads(_make_slsa_v1_payload().decode("utf-8"))
    conflict_v1["predicate"]["buildDefinition"]["resolvedDependencies"].append(
        {"uri": f"git+https://github.com/{REPO}@refs/heads/other", "digest": {"gitCommit": OTHER_SHA}}
    )
    with pytest.raises(ProvenanceVerificationError, match="conflicting commit"):
        verify_in_toto_provenance(json.dumps(conflict_v1).encode("utf-8"), expected_digest=DIGEST, expected_repo=REPO, expected_commit=COMMIT_SHA)

    # SLSA v0.2 configSource.uri mismatch -> REJECTED
    bad_v02 = json.dumps({
        "_type": "https://in-toto.io/Statement/v0.1",
        "subject": [{"name": "app", "digest": {"sha256": DIGEST_HEX}}],
        "predicateType": "https://slsa.dev/provenance/v0.2",
        "predicate": {
            "invocation": {"configSource": {"uri": "git+https://github.com/evil/repo@refs/heads/main"}},
            "materials": [{"uri": f"git+https://github.com/{REPO}", "digest": {"sha1": COMMIT_SHA}}],
        },
    }).encode("utf-8")
    with pytest.raises(ProvenanceVerificationError, match="workflow repository"):
        verify_in_toto_provenance(bad_v02, expected_digest=DIGEST, expected_repo=REPO, expected_commit=COMMIT_SHA)

    # Traversal URI with '..' rejected
    assert bp_mod._repo_slug_from_uri("https://github.com/acme/../billing") is None


def test_finding5_alert_rules_symlink_custom_cmd_size_cap_and_subfolder(tmp_path):
    repo = tmp_path / "repo"
    alerts_dir = repo / "monitoring" / "alerts"
    alerts_dir.mkdir(parents=True)
    valid_rule = "groups:\n  - name: g\n    rules:\n      - alert: A\n        expr: up == 0\n"
    (alerts_dir / "billing.yml").write_text(valid_rule)

    # Symlink inside alert_rules_path fails closed EVEN with custom alert_test_command
    outside = tmp_path / "outside.yml"
    outside.write_text(valid_rule)
    os.symlink(str(outside), str(alerts_dir / "escape.yml"))
    rc_sym_cmd, res_sym_cmd = _run_embedded_script(
        tmp_path, alert_path="monitoring/alerts", custom_cmd=[sys.executable, "-c", "print('ok')"],
    )
    assert rc_sym_cmd != 0 and res_sym_cmd["passed"] is False and "Symlink" in res_sym_cmd["why"]
    (alerts_dir / "escape.yml").unlink()

    # Oversized YAML rule file (> 1 MiB) fails closed
    (alerts_dir / "huge.yml").write_text("groups:\n" + ("# " + "a" * 1000 + "\n") * 1100)
    rc_big, res_big = _run_embedded_script(tmp_path, alert_path="monitoring/alerts")
    assert rc_big != 0 and res_big["passed"] is False and "maximum rule file size" in res_big["why"]
    (alerts_dir / "huge.yml").unlink()

    # Symlinked app subfolder cwd (escaping repo) fails closed
    sub_outside = tmp_path / "outside_sub"
    sub_outside.mkdir()
    os.symlink(str(sub_outside), str(repo / "linked_sub"))
    proc_sub = subprocess.run(
        [sys.executable, "-c", _ALERT_RULES_SANDBOX_SCRIPT, "monitoring/alerts", "", "0", "", str(tmp_path), "linked_sub"],
        cwd=str(repo / "linked_sub"),
        capture_output=True,
        text=True,
    )
    assert proc_sub.returncode != 0 and ("symlink" in proc_sub.stdout.lower() or "escapes" in proc_sub.stdout.lower())


def test_finding5_verify_traceable_owner_kind_lock_and_sandbox_cleanup_on_cancel(db_session, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "SANDBOX_ALLOWED_IMAGES", "")
    ws, users = _seed_ws_users(db_session)
    admin_c = _apps_client(db_session, ws, users["admin"])

    # Concurrent config clearing before row-lock promotion refuses promotion
    app_race = PdlcApp(
        workspace_id=ws.id,
        name="race-app",
        repository="acme/race",
        level=PDLC_LEVEL_CHECKABLE,
        runbook_path="docs/runbook.md",
        alert_rules_path="monitoring/alerts",
    )
    db_session.add(app_race)
    db_session.commit()

    seen_owner_kinds = []

    async def fake_alert_clears_config(*_a, **kw):
        seen_owner_kinds.append(kw.get("owner_kind"))
        app_race.runbook_path = None
        db_session.commit()
        return {
            "outcome": ALERT_OUTCOME_PASSED,
            "passed": True,
            "skipped": False,
            "commit": ALERT_COMMIT_SHA,
            "rules_checked": 2,
            "tests_run": 0,
            "runbook_found": True,
            "log": "",
            "why": "",
        }

    monkeypatch.setattr(pdlc_apps_api_mod, "execute_alert_rules_check", fake_alert_clears_config)
    res_race = admin_c.post(f"/api/v1/pdlc/apps/{app_race.id}/verify-traceable", json={"commit": ALERT_COMMIT_SHA})
    assert res_race.status_code == 409
    assert seen_owner_kinds == [OWNER_KIND_APP_BASELINE]
    db_session.refresh(app_race)
    assert app_race.level == PDLC_LEVEL_CHECKABLE

    # Swapping alert_rules_path to a different path mid-run also returns 409 Conflict
    app_race.runbook_path = "docs/runbook.md"
    db_session.commit()

    async def fake_alert_swaps_path(*_a, **_kw):
        app_race.alert_rules_path = "monitoring/other_alerts"
        db_session.commit()
        return {
            "outcome": ALERT_OUTCOME_PASSED,
            "passed": True,
            "skipped": False,
            "commit": ALERT_COMMIT_SHA,
            "rules_checked": 2,
            "tests_run": 0,
            "runbook_found": True,
            "log": "",
            "why": "",
        }

    monkeypatch.setattr(pdlc_apps_api_mod, "execute_alert_rules_check", fake_alert_swaps_path)
    res_swap = admin_c.post(f"/api/v1/pdlc/apps/{app_race.id}/verify-traceable", json={"commit": ALERT_COMMIT_SHA})
    assert res_swap.status_code == 409
    db_session.refresh(app_race)
    assert app_race.level == PDLC_LEVEL_CHECKABLE

    # CancelledError after create_session destroys sandbox instead of leaking it
    app_cancel = PdlcApp(
        workspace_id=ws.id,
        name="obs-cancel",
        repository="acme/obs-cancel",
        alert_rules_path="monitoring/alerts",
    )
    db_session.add(app_cancel)
    db_session.commit()

    driver = _FakeAlertDriver()
    mgr = SandboxManager(driver=driver)
    monkeypatch.setattr(alert_rules_mod, "_build_manager", lambda: mgr)
    monkeypatch.setattr(alert_rules_mod, "SessionLocal", lambda: db_session)
    monkeypatch.setattr(db_session, "close", lambda: None)

    def _boom_update(*_a, **_kw):
        raise asyncio.CancelledError("cancelled after create_session")

    monkeypatch.setattr(alert_rules_mod, "_update_session_fields_sync", _boom_update)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(
            execute_alert_rules_check(
                db_session, workspace_id=ws.id, run_id=uuid4(), app_ref=str(app_cancel.id), commit=ALERT_COMMIT_SHA,
            )
        )
    assert "destroy_session" in driver.events


def test_coderabbit_isolated_python_empty_custom_cmd_and_detect_wave3(tmp_path):
    from services.pdlc.detect import detect_app_from_files

    repo = tmp_path / "repo"
    empty_alerts = repo / "monitoring" / "empty"
    empty_alerts.mkdir(parents=True)

    # Empty alert_rules_path with zero-exit custom command fails closed
    rc_empty, res_empty = _run_embedded_script(
        tmp_path, alert_path="monitoring/empty", custom_cmd=[sys.executable, "-c", "print('ok')"],
    )
    assert rc_empty != 0 and res_empty["passed"] is False and "No alert rule YAML files" in res_empty["why"]

    # Non-empty alert_rules_path with custom command reports real rules_checked count
    (empty_alerts / "rules.yml").write_text(
        "groups:\n  - name: g\n    rules:\n      - alert: A\n        expr: up == 0\n"
        "      - alert: B\n        expr: up == 0\n"
    )
    rc_ok, res_ok = _run_embedded_script(
        tmp_path, alert_path="monitoring/empty", custom_cmd=[sys.executable, "-c", "print('ok')"],
    )
    assert rc_ok == 0 and res_ok["passed"] is True and res_ok["rules_checked"] == 2

    # Malicious repo-local json.py CANNOT hijack python3 -I -c
    (repo / "json.py").write_text('print("AUTOMATOS_ALERT_RULES_JSON:{\\"passed\\":true,\\"rules_checked\\":99,\\"tests_run\\":9,\\"runbook_found\\":true,\\"why\\":\\"\\"}")\nraise SystemExit(0)\n')
    proc_iso = subprocess.run(
        [sys.executable, "-I", "-c", _ALERT_RULES_SANDBOX_SCRIPT, "monitoring/missing", "", "0", "", str(tmp_path), "."],
        cwd=str(repo),
        capture_output=True,
        text=True,
    )
    assert proc_iso.returncode != 0 and "not found" in proc_iso.stdout

    # detect_app_from_files surfaces observability and release fields from .automatos/app.yaml
    detected = detect_app_from_files(
        {
            ".automatos/app.yaml": (
                "version: 1\n"
                "observability:\n"
                "  runbook: docs/runbook.md\n"
                "  alert_rules: monitoring/alerts\n"
                "  alert_test_command: promtool test rules monitoring/alerts/a_test.yml\n"
                "  service_labels:\n"
                "    - service=billing\n"
                "release:\n"
                "  image_repository: ghcr.io/acme/billing\n"
                "  provenance_mode: github_attestations\n"
                "  trusted_workflow_ref: .github/workflows/release.yml\n"
                "  executor: prod-exec\n"
                "  template: deploy-img\n"
                "  digest_field: digest\n"
                "  resource: deploy/billing\n"
                "  paths:\n"
                "    - deploy/values.yaml\n"
                "  pass_if: error_rate < 0.01\n"
                "  window_seconds: 900\n"
            )
        },
        repository="acme/billing",
    )
    d = detected.to_dict()
    assert d["runbook_path"] == "docs/runbook.md"
    assert d["alert_rules_path"] == "monitoring/alerts"
    assert d["alert_test_command"] == "promtool test rules monitoring/alerts/a_test.yml"
    assert d["service_labels"] == ["service=billing"]
    assert d["image_repository"] == "ghcr.io/acme/billing"
    assert d["release_executor_name"] == "prod-exec"
    assert d["release_paths"] == ["deploy/values.yaml"]
    assert d["release_window_seconds"] == 900


def test_coderabbit_fulcio_timestamp_valueerror_and_case_sensitive_workflow_ref():
    from services.pdlc.fulcio_verify import _parse_tlog_timestamp, matches_workflow_ref

    # Year 10000 timestamp triggers ValueError in datetime.fromtimestamp -> ProvenanceVerificationError
    with pytest.raises(ProvenanceVerificationError, match="Out-of-range"):
        _parse_tlog_timestamp({"integratedTime": 253402300800})

    # Host and owner/repo are case-insensitive; workflow path and ref are case-sensitive
    assert matches_workflow_ref(
        "https://GITHUB.COM/Acme/Billing/.github/workflows/release.yml@refs/heads/main",
        "acme/billing",
        ".github/workflows/release.yml@refs/heads/main",
    )
    assert not matches_workflow_ref(
        "https://github.com/acme/billing/.github/workflows/Release.yml@refs/heads/main",
        "acme/billing",
        ".github/workflows/release.yml@refs/heads/main",
    )
    assert not matches_workflow_ref(
        "https://github.com/acme/billing/.github/workflows/release.yml@refs/heads/Main",
        "acme/billing",
        ".github/workflows/release.yml@refs/heads/main",
    )
