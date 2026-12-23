"""The enterprise test install on kind (deploy/kind/enterprise) stays in step with what it copies.

Its manifests repeat facts that live elsewhere: compose's image pins, the chart's Service names and
ports, the paths the chart's Ingress sends to the API, the newest Kubernetes the chart supports,
the claims in strict-workspaces.yaml. A drift in any of them breaks the install on someone's machine and in no CI
lane, so each is held here. ``module.py`` is run against a scripted identity provider and API, and the
script against stand-ins for kind, docker and tailscale.

No Docker, no cluster, no network.
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
from pathlib import Path

import httpx
import pytest
import yaml

_REPO = Path(__file__).resolve().parents[2]
KIND = _REPO / "deploy" / "kind"
HERE = KIND / "enterprise"
SCRIPT = (HERE / "enterprise.sh").read_text(encoding="utf-8")
COMPOSE = yaml.safe_load((_REPO / "docker-compose.yml").read_text(encoding="utf-8"))["services"]
CHART = _REPO / "charts" / "automatos"
PINNED = re.compile(r"^[^\s@]+:[\w][\w.-]{0,127}@sha256:[0-9a-f]{64}$")
APP = "https://install.test:9443"
KEYCLOAK = "https://install.test:9444"
NODE = "automatos-enterprise-control-plane"


def _documents(path: Path) -> list[dict]:
    return [document for document in yaml.safe_load_all(path.read_text(encoding="utf-8")) if document]


def _named(path: Path, kind: str) -> dict[str, dict]:
    return {d["metadata"]["name"]: d for d in _documents(path) if d["kind"] == kind}


def _images(path: Path) -> dict[str, str]:
    workloads = {**_named(path, "Deployment"), **_named(path, "StatefulSet")}
    return {name: c["image"] for name, w in workloads.items() for c in w["spec"]["template"]["spec"]["containers"]}


VALUES = yaml.safe_load((HERE / "values.yaml").read_text(encoding="utf-8"))
GATEWAY = _named(HERE / "edge.yaml", "ConfigMap")["gateway"]["data"]["nginx.conf"]


@pytest.mark.parametrize("name", ["stores.yaml", "edge.yaml", "war-room.yaml"])
def test_every_image_is_pinned_as_tag_at_digest(name: str) -> None:
    images = _images(HERE / name)
    assert images and {k: v for k, v in images.items() if not PINNED.match(v)} == {}


def test_the_stores_stay_on_composes_tag_lines() -> None:
    for name, image in _images(HERE / "stores.yaml").items():
        assert image.split("@", 1)[0] == COMPOSE[name]["image"].split("@", 1)[0], name


def test_the_node_runs_the_newest_kubernetes_the_chart_supports_by_digest() -> None:
    workflow = (_REPO / ".github" / "workflows" / "chart.yml").read_text(encoding="utf-8")
    newest = re.search(r"^  KUBERNETES_NEWEST: (\S+)$", workflow, re.M).group(1)
    ours = re.search(r"^NODE_IMAGE=(\S+)$", SCRIPT, re.M).group(1)
    assert PINNED.match(ours) and ours.startswith(f"kindest/node:v{newest}@")


def test_the_gateway_sends_the_api_what_the_charts_ingress_does() -> None:
    ingress = (CHART / "templates" / "ingress.yaml").read_text(encoding="utf-8")
    to_the_api = re.findall(r"- path: (\S+)\s+pathType: (\w+)\s+backend:\s+service:\s+name: \{\{ \$fullname \}\}-api", ingress)
    assert sorted(to_the_api) == [("/.well-known/automatos.json", "Exact"), ("/api", "Prefix"), ("/ws", "Prefix")]
    assert "location ~ ^/(api|ws)(/|$) { proxy_pass http://$api; }" in GATEWAY
    assert "location = /.well-known/automatos.json { proxy_pass http://$api; }" in GATEWAY


def test_the_gateway_reaches_the_charts_services() -> None:
    for variable, template in {"api": "api-service.yaml", "web": "frontend.yaml"}.items():
        service = (CHART / "templates" / template).read_text(encoding="utf-8").split("kind: Service\n", 1)[1]
        name = re.search(r'name: \{\{ include "automatos\.fullname" \. \}\}(-\w+)$', service, re.M).group(1)
        port = re.search(r"^      port: (\d+)$", service, re.M).group(1)
        assert f"set ${variable} automatos{name}.automatos.svc.cluster.local:{port};" in GATEWAY


def test_the_cluster_publishes_the_gateways_ports_on_loopback_only() -> None:
    (node,) = yaml.safe_load((HERE / "cluster.yaml").read_text(encoding="utf-8"))["nodes"]
    published = {(m["hostPort"], m["containerPort"]) for m in node["extraPortMappings"]}
    service = _named(HERE / "edge.yaml", "Service")["gateway"]["spec"]["ports"]
    assert published == {(p["port"], p["nodePort"]) for p in service}
    assert {m["listenAddress"] for m in node["extraPortMappings"]} == {"127.0.0.1"}


def test_the_claims_are_the_ones_the_shared_volume_file_makes() -> None:
    made = {(c["metadata"]["namespace"], c["metadata"]["name"])
            for c in _documents(KIND / "strict-workspaces.yaml") if c["kind"] == "PersistentVolumeClaim"}
    sides = VALUES["workspaces"]
    assert made == {("automatos", sides["api"]["existingClaim"]),
                    (VALUES["worker"]["namespace"], sides["worker"]["existingClaim"])}


def test_automatos_connects_as_a_role_that_is_no_superuser() -> None:
    init = _named(HERE / "stores.yaml", "ConfigMap")["postgres-init"]["data"]["10-automatos.sh"]
    assert "CREATE ROLE automatos LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE" in init
    assert 'database="postgresql://automatos:' in SCRIPT


def test_the_sign_in_pages_files_are_where_its_css_and_keycloak_look() -> None:
    """A missing one shows Keycloak's own page, or stops its pod: a font is the web app's, not a copy."""
    spec = _named(HERE / "edge.yaml", "Deployment")["keycloak"]["spec"]["template"]["spec"]
    (volume,) = [v["configMap"] for v in spec["volumes"] if v["name"] == "sign-in"]
    mounted = {item["key"]: item["path"] for item in volume["items"]}
    ours = {path.name for path in (HERE / "sign-in").iterdir()}
    fonts = set(re.findall(r'--from-file="\$fonts/([\w.-]+)"', SCRIPT))
    assert set(mounted) == ours | fonts
    assert all((_REPO / "frontend" / "app" / "fonts" / "core" / font).is_file() for font in fonts)
    css = (HERE / "sign-in" / "automatos.css").read_text(encoding="utf-8")
    assert {f"resources/fonts/{name}" for name in re.findall(r'url\("\.\./fonts/([^"]+)"\)', css)} == {mounted[f] for f in fonts}
    assert '"loginTheme": "automatos"' in SCRIPT


def test_the_reader_may_only_read() -> None:
    rules = [r for kind in ("Role", "ClusterRole")
             for role in _named(HERE / "war-room.yaml", kind).values() for r in role["rules"]]
    may = {(group, resource, verb) for r in rules
           for group in r["apiGroups"] for resource in r["resources"] for verb in r["verbs"]}
    listed = {("", "pods"), ("", "nodes"), ("events.k8s.io", "events"), ("apps", "deployments"),
              ("apps", "replicasets"), ("autoscaling", "horizontalpodautoscalers")}
    assert may == {(*what, verb) for what in listed for verb in ("get", "list")} | {("", "pods/log", "get")}


def test_no_password_is_in_a_processs_arguments() -> None:
    """Anyone on the machine can list them, a container's too."""
    stores = (HERE / "stores.yaml").read_text(encoding="utf-8")
    assert "-v password=" not in stores and "--requirepass" not in stores and "redis-cli -a" not in stores
    assert "--from-literal=Corefile=" in SCRIPT and SCRIPT.count("--from-literal") == 1


def test_a_mac_can_run_the_script() -> None:
    """Its bash is 3.2, where a quoted brace in a replacement keeps its backslash, and it has no ``timeout``."""
    assert not re.search(r"^\s*timeout ", SCRIPT, re.M)
    assert not re.search(r"\$\{\w+/", SCRIPT)


def _module():
    spec = importlib.util.spec_from_file_location("kind_enterprise_module", HERE / "module.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PACKAGE = {"manifest": {"module": {"id": "automatos.war-room", "scopes": ["records:read"]}}, "files": {}, "signature": {}}


def _install(calls: list, *, already_on: bool = False, password: str = "right", scopes_match: bool = True):
    """An identity provider and an API that answer as the real ones do, for httpx.MockTransport."""
    def answer(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        address, path = str(request.url), request.url.path
        if path == "/api/v1/auth/oidc/start":
            return httpx.Response(303, headers={"location": f"{KEYCLOAK}/form"})
        if address == f"{KEYCLOAK}/form":
            return httpx.Response(200, text=f'<form id="kc-form-login" action="{KEYCLOAK}/send?a=1&amp;b=2" method="post">')
        if address == f"{KEYCLOAK}/send?a=1&b=2":
            right = f"password={password}" in request.content.decode()
            return httpx.Response(302, headers={"location": f"{APP}/api/v1/auth/oidc/callback?code=c"}) if right else httpx.Response(200)
        if path == "/api/v1/auth/oidc/callback":
            return httpx.Response(303, headers={"location": "/settings"})
        if path.endswith("/package"):
            return httpx.Response(200, json={"version": "0.2.0"})
        if path.endswith("/on"):
            shown = {"prefix": "ak_srv_live", "scopes_match": scopes_match}
            return httpx.Response(200, json={"module": {"key": shown}, "key": None if already_on else {"secret": "first"}})
        return httpx.Response(200, json={"module": {}, "key": {"secret": "rotated"}})
    return httpx.Client(transport=httpx.MockTransport(answer))


def _given(**changes):
    return {"app": APP, "username": "admin", "password": "right", "package": PACKAGE, **changes}


def test_module_signs_in_then_switches_the_module_on_with_the_manifests_scopes() -> None:
    module, calls = _module(), []
    browser = _install(calls)
    module.sign_in(browser, _given())
    assert module.switch_on(browser, APP, PACKAGE) == {"id": "automatos.war-room", "version": "0.2.0", "key": "first"}
    bodies = {c.url.path.rsplit("/", 1)[1]: json.loads(c.content) for c in calls if c.url.path.startswith("/api/modules/")}
    assert bodies == {"package": {**PACKAGE, "services_confirmed": True}, "on": {"scopes": ["records:read"]}}


def test_module_keeps_the_key_the_running_reader_holds() -> None:
    """A second rotation within the first one's overlap revokes the key the first one made."""
    calls: list = []
    browser = _install(calls, already_on=True)
    assert _module().switch_on(browser, APP, PACKAGE, "ak_srv_live-and-more")["key"] == "ak_srv_live-and-more"
    assert not [c for c in calls if c.url.path.endswith("/rotate")]


@pytest.mark.parametrize("kept, scopes_match", [(None, True), ("ak_srv_older", True), ("ak_srv_live-and-more", False)])
def test_module_rotates_a_key_that_is_lost_replaced_or_short_of_a_scope(kept: str | None, scopes_match: bool) -> None:
    browser = _install([], already_on=True, scopes_match=scopes_match)
    assert _module().switch_on(browser, APP, PACKAGE, kept)["key"] == "rotated"


def test_module_says_which_step_a_wrong_password_failed_at() -> None:
    module = _module()
    with pytest.raises(module.Refused, match="send the form"):
        module.sign_in(_install([]), _given(password="wrong"))


def test_the_shell_reads_nothing_after_main() -> None:
    """``up`` runs for many minutes: a shell that came back to a file edited meanwhile would run
    whatever then stood at its place in it, and ``down`` deletes the passwords."""
    assert SCRIPT.splitlines()[-1] == 'main "$@"; exit'


CLUSTER_MADE_HERE = "node-1"
STAND_INS = {
    "kind": 'echo "kind $*" >> "$CALLS"; [ "$*" != "get clusters" ] || echo automatos-enterprise',
    "docker": 'echo "docker $*" >> "$CALLS"; [ "$1" != inspect ] || echo node-1',
    "tailscale": 'echo "tailscale $*" >> "$CALLS"; [ "$2" != status ] || { [ -n "$SERVED" ] && echo "$SERVED"; }',
}


def _run(tmp_path: Path, command: str, *, made: str | None = CLUSTER_MADE_HERE, served: str = "{}"):
    """``enterprise.sh command`` for a folder that made the cluster ``made``: the result, the folder, the calls."""
    tools, state, calls = tmp_path / "tools", tmp_path / "state", tmp_path / "calls"
    for name, body in STAND_INS.items():
        tools.mkdir(exist_ok=True)
        (tools / name).write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
        (tools / name).chmod(0o755)
    if made is not None:
        (state / "secrets").mkdir(parents=True)
        (state / "host").write_text("install.test", encoding="utf-8")
        (state / "node").write_text(made, encoding="utf-8")
    calls.touch()
    path = f"{tools}{os.pathsep}{os.defpath}"
    done = subprocess.run(["bash", str(HERE / "enterprise.sh"), command], capture_output=True, text=True, timeout=60,
                          env={"PATH": path, "HOME": str(tmp_path), "ENTERPRISE_STATE": str(state),
                               "CALLS": str(calls), "SERVED": served})
    return done, state, calls.read_text(encoding="utf-8")


def _served(**targets: str) -> str:
    return json.dumps({"Web": {f"install.test:{port[1:]}": {"Handlers": {"/": {"Proxy": target}}}
                               for port, target in targets.items()}})


def test_down_deletes_the_cluster_its_folder_made(tmp_path: Path) -> None:
    done, state, calls = _run(tmp_path, "down")
    assert done.returncode == 0, done.stderr
    assert "kind delete cluster" in calls and not state.exists()


@pytest.mark.parametrize("command", ["down", "stop", "upgrade", "up"])
def test_a_folder_that_did_not_make_the_cluster_cannot_touch_it(tmp_path: Path, command: str) -> None:
    done, state, calls = _run(tmp_path, command, made="another-node")
    assert done.returncode == 1 and "was not made from" in done.stderr
    assert (state / "secrets").is_dir()
    assert {line for line in calls.splitlines()} <= {"kind get clusters", f"docker inspect -f {{{{.Id}}}} {NODE}"}


def test_up_with_a_new_folder_leaves_another_folders_cluster_alone(tmp_path: Path) -> None:
    done, state, _ = _run(tmp_path, "up", made=None)
    assert done.returncode == 1 and "was not made from" in done.stderr and not state.exists()


def test_unexpose_takes_back_only_what_is_sent_to_this_install(tmp_path: Path) -> None:
    served = _served(p9443="https+insecure://localhost:9443", p9444="http://127.0.0.1:8080", p443="http://127.0.0.1:3000")
    done, _, calls = _run(tmp_path, "unexpose", served=served)
    assert done.returncode == 0, done.stderr
    assert [line for line in calls.splitlines() if line.endswith(" off")] == ["tailscale serve --https=9443 off"]


def test_unexpose_fails_when_tailscale_does_not_say_what_it_serves(tmp_path: Path) -> None:
    done, _, _ = _run(tmp_path, "unexpose", served="")
    assert done.returncode == 1 and "did not say" in done.stderr
