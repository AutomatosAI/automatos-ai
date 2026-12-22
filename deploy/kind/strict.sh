#!/usr/bin/env bash
# =============================================================================
# The chart under a strict namespace (PRD-280 US-100), run by chart.yml's install lane
# on a kind cluster it has just created, with the images it has just built loaded.
#
#   deploy/kind/strict.sh prepare      datastores and the collector in their own namespace;
#                                      the chart's namespace and the worker's, labelled, each
#                                      with its Secret; the agent-files volume's two claims
#   deploy/kind/strict.sh install      helm install with strict-values.yaml (its header
#                                      lists what is on and what is not exercised)
#   deploy/kind/strict.sh check        every pod the release makes against "restricted";
#                                      every container's root file system read-only; the
#                                      worker as uid 1000, sharing its files with the API;
#                                      the memory store as uid 1000 on a read-only root,
#                                      requiring the key the API sends, and its writes,
#                                      snapshots and deletes, through the API's pod
#   deploy/kind/strict.sh replicas     the API raised to two replicas on the one data volume:
#                                      each reads the other's files, one runs the schedules,
#                                      and the other takes over once that one is killed
#   deploy/kind/strict.sh enterprise   the enterprise edition rendered with the lane's values
#                                      and strict-enterprise-values.yaml: every pod of it
#                                      against "restricted" and its read-only roots, as `check`
#                                      does; then its web pod, the enterprise web image built in
#                                      this run, started in the probe namespace: it must become
#                                      ready, send a page to sign in, and answer the sign-in page
#                                      with the media origin it was given in its policy
#   deploy/kind/strict.sh diagnostics  pods, events and logs (and each container's last
#                                      crash), after a failure
#
# `enterprise` proves no sign-in: no identity provider runs (none is faked), and the
# enterprise API is rendered and dry-run, not started.
#
# The chart's namespace holds the chart's pods but the worker's; the worker has a namespace
# of its own (PRD-280 US-202), with its own Secret. Both enforce, warn and audit at
# "restricted": every pod, the worker's included (US-201), must pass it. The operator's part
# is done here as an operator would: the namespaces and their labels, both Secrets, and two
# claims, one in each namespace, bound to one folder on the kind node. `check` also creates
# every pod the release makes, the migration Job's included (its pod is gone once the hook
# succeeds), as a server-side dry run in a third namespace that enforces "restricted", and
# fails on any refusal, naming the pod and each violation. From the same pod specs it
# requires a read-only root on every container and init container, then tries a write in
# each running one.
#
# Needs: kubectl and helm on a cluster kubectl already reaches, docker (to make the shared
# folder on the kind node, "$CLUSTER-control-plane"), openssl, python3.
# =============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
NS=automatos
WORKER_NS=automatos-worker
STORES_NS=automatos-datastores
PROBE_NS=automatos-restricted-probe
RELEASE=automatos
POD_SPECS="$ROOT/scripts/ci/chart_pod_specs.py"
# The kind node, and the folder on it both claims of the agent-files volume are bound to
# (deploy/kind/strict-workspaces.yaml). Group 1000, the pods' group, may write it.
KIND_NODE="${CLUSTER:-automatos-ci}-control-plane"
SHARED_FOLDER=/var/lib/automatos-ci/workspaces
# The folder behind the API's data volume (deploy/kind/strict-api-data.yaml), and the lock that
# makes one replica the scheduler (orchestrator/core/jobs/leadership.py's SCHEDULER_LOCK_KEY).
API_DATA_FOLDER=/var/lib/automatos-ci/api-data
SCHEDULER_LOCK_KEY=2760000001
# PostgreSQL drops a holder that vanished within a minute; a killed pod's lock is free at once.
TAKEOVER_TIMEOUT_S=120
# The pods the probe namespace must see, and admit.
EXPECTED_PODS=("$RELEASE-api" "$RELEASE-frontend" "$RELEASE-worker" "$RELEASE-migrate" "$RELEASE-qdrant")
# Each running component's namespace.
declare -A COMPONENT_NS=([api]="$NS" [frontend]="$NS" [worker]="$WORKER_NS")
# The running containers whose root file system must refuse a write, each with a file of the image
# that its process may write on a writable root (it owns it, or it is root), so a refusal
# can only be the read-only root's. Opened for appending, nothing written. Then those
# with a scratch /tmp.
declare -A WRITABLE_ON_A_WRITABLE_ROOT=(
    [api]=/app/main.py
    [frontend]=/app/server.js
    [worker]=/app/main.py
)
SCRATCH_TMP=(api worker)
# The worker's user (services/workspace-worker/Dockerfile's USER, the chart's runAsUser), and
# the file it writes on its volume, which the API must then read on its own claim.
WORKER_UID=1000
WORKSPACE_PROBE=/workspaces/.strict-probe
# The memory store's one pod (PRD-280 US-601) and the user the chart runs it as. No file of its
# image is uid 1000's, so a refused write could not tell a read-only root from a permission:
# `check` reads the root's mount options instead. Run in the API's pod, QDRANT_ASK prints the
# store's answer to GET /collections without the API's key, then with it.
QDRANT_POD="$RELEASE-qdrant-0"
QDRANT_UID=1000
QDRANT_ASK='import os, urllib.error, urllib.request
def ask(headers):
    request = urllib.request.Request(os.environ["QDRANT_URL"] + "/collections", headers=headers)
    try:
        return urllib.request.urlopen(request, timeout=10).status
    except urllib.error.HTTPError as error:
        return error.code
print(ask({}), ask({"api-key": os.environ["QDRANT_API_KEY"]}))'
# Run in the API's pod with the image's own Python and urllib, QDRANT_WRITES uses each path the
# store writes, with the API's key: it creates a collection, adds a point, takes a snapshot and
# lists it, then deletes the snapshot and the collection. One line per step, its status code
# (never the key); it exits non-zero on the first answer that is not 200.
QDRANT_WRITES='import json, os, sys, urllib.error, urllib.request
base = os.environ["QDRANT_URL"] + "/collections/strict-probe"
headers = {"api-key": os.environ["QDRANT_API_KEY"], "Content-Type": "application/json"}
def call(step, method, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(base + path, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            status, result = response.status, json.load(response).get("result")
    except urllib.error.HTTPError as error:
        status, result = error.code, None
    print(step, status)
    if status != 200:
        sys.exit(1)
    return result
call("create collection", "PUT", "", {"vectors": {"size": 4, "distance": "Cosine"}})
call("add point", "PUT", "/points?wait=true", {"points": [{"id": 1, "vector": [0.1, 0.2, 0.3, 0.4]}]})
snapshot = call("take snapshot", "POST", "/snapshots?wait=true")["name"]
listed = snapshot in [item["name"] for item in call("list snapshots", "GET", "/snapshots")]
print("snapshot listed", listed)
call("delete snapshot", "DELETE", "/snapshots/" + snapshot + "?wait=true")
call("delete collection", "DELETE", "")
sys.exit(0 if listed else 1)'
# The enterprise edition (PRD-277): its values over the lane's, the web pod started from its
# render, and the media origin those values give the web server (frontend.mediaOrigins).
ENTERPRISE_VALUES="$ROOT/deploy/kind/strict-enterprise-values.yaml"
ENTERPRISE_WEB="$RELEASE-frontend"
ENTERPRISE_MEDIA_ORIGIN=https://media.ci.invalid
ENTERPRISE_READY_TIMEOUT=180s
# "<status> <Content-Security-Policy>" of one path, asked from inside the web pod with the
# image's own node, redirects not followed (as frontend/scripts/check-enterprise-image.sh asks).
ANSWER_JS='fetch(`http://127.0.0.1:${process.env.PORT || 3000}${process.argv[1]}`, { redirect: "manual" }).then((r) => console.log(`${r.status} ${r.headers.get("content-security-policy") || ""}`), () => console.log("0"))'

log() { printf '\n==> %s\n' "$*"; }

label_namespace() {  # NAMESPACE ENFORCE-LEVEL
    kubectl create namespace "$1" --dry-run=client -o yaml | kubectl apply -f - >/dev/null &&
    kubectl label --overwrite namespace "$1" \
        "pod-security.kubernetes.io/enforce=$2" pod-security.kubernetes.io/enforce-version=latest \
        pod-security.kubernetes.io/warn=restricted pod-security.kubernetes.io/warn-version=latest \
        pod-security.kubernetes.io/audit=restricted pod-security.kubernetes.io/audit-version=latest >/dev/null
}

# A Secret from KEY=VALUE pairs, created or replaced: NAMESPACE NAME KEY=VALUE...
apply_secret() {
    local namespace="$1" name="$2" pair literals=()
    shift 2
    for pair in "$@"; do literals+=("--from-literal=$pair"); done
    kubectl -n "$namespace" create secret generic "$name" "${literals[@]}" \
        --dry-run=client -o yaml | kubectl apply -f - >/dev/null
}

prepare_datastores() {  # PG-PASSWORD REDIS-PASSWORD
    log "Datastores and the collector in $STORES_NS (random passwords)"
    kubectl create namespace "$STORES_NS" --dry-run=client -o yaml | kubectl apply -f - >/dev/null
    apply_secret "$STORES_NS" e2e-datastores "POSTGRES_PASSWORD=$1" "REDIS_PASSWORD=$2"
    kubectl -n "$STORES_NS" apply -f "$ROOT/deploy/kind/datastores.yaml" >/dev/null
    kubectl -n "$STORES_NS" create configmap otel-collector \
        --from-file=collector.yaml="$ROOT/deploy/otel/collector.yaml" \
        --from-file=otel-debug.yaml="$ROOT/deploy/kind/otel-debug.yaml" \
        --dry-run=client -o yaml | kubectl apply -f - >/dev/null
    kubectl -n "$STORES_NS" apply -f "$ROOT/deploy/kind/otel-collector.yaml" >/dev/null
}

# The two namespaces and their Secrets: the API's whole one, and the worker's with only what
# the worker reads, the internal token the same in both (PRD-280 US-202).
prepare_namespaces() {  # PG-PASSWORD REDIS-PASSWORD
    local database="postgresql://postgres:$1@postgres.$STORES_NS:5432/orchestrator_db"
    local redis="redis://:$2@redis.$STORES_NS:6379/0" token fernet
    token="$(openssl rand -hex 24)"
    fernet="$(python3 -c 'import base64, os; print(base64.urlsafe_b64encode(os.urandom(32)).decode())')"
    log "The chart's namespace $NS and the worker's $WORKER_NS: each enforces, warns and audits restricted"
    label_namespace "$NS" restricted
    label_namespace "$WORKER_NS" restricted
    apply_secret "$NS" automatos-secrets "DATABASE_URL=$database" "REDIS_URL=$redis" \
        "API_KEY=$(openssl rand -hex 24)" "CREDENTIAL_ENCRYPTION_KEY=$fernet" \
        "WORKER_INTERNAL_TOKEN=$token" "OTEL_EXPORTER_OTLP_HEADERS=x-automatos-ci=1" \
        "QDRANT_API_KEY=$(openssl rand -hex 24)"
    apply_secret "$WORKER_NS" automatos-worker-secrets "DATABASE_URL=$database" "REDIS_URL=$redis" \
        "WORKER_INTERNAL_TOKEN=$token" "OTEL_EXPORTER_OTLP_HEADERS=x-automatos-ci=1"
}

# The agent-files volume across the two namespaces: one folder on the node, group 1000's, and
# a claim in each namespace bound to a volume on it, as an operator binds two claims to one
# file system.
prepare_workspaces() {
    log "The agent-files volume: $SHARED_FOLDER on $KIND_NODE, a claim in $NS and one in $WORKER_NS"
    docker exec "$KIND_NODE" sh -c "mkdir -p '$SHARED_FOLDER' && chown 0:1000 '$SHARED_FOLDER' && chmod 2770 '$SHARED_FOLDER'"
    kubectl apply -f "$ROOT/deploy/kind/strict-workspaces.yaml" >/dev/null
}

# The API's data volume as storage every replica can mount: one folder on the node, group 1000's.
prepare_api_data() {
    log "The API's data volume: $API_DATA_FOLDER on $KIND_NODE, ReadWriteMany"
    docker exec "$KIND_NODE" sh -c "mkdir -p '$API_DATA_FOLDER' && chown 0:1000 '$API_DATA_FOLDER' && chmod 2770 '$API_DATA_FOLDER'"
    kubectl apply -f "$ROOT/deploy/kind/strict-api-data.yaml" >/dev/null
}

cmd_prepare() {
    local pg_password redis_password
    pg_password="$(openssl rand -hex 16)"
    redis_password="$(openssl rand -hex 16)"
    prepare_datastores "$pg_password" "$redis_password"
    prepare_namespaces "$pg_password" "$redis_password"
    prepare_workspaces
    prepare_api_data
    # The kubelet pulls the digest-pinned datastores itself, so allow for the pull.
    kubectl -n "$STORES_NS" rollout status deploy/postgres --timeout=300s
    kubectl -n "$STORES_NS" rollout status deploy/redis --timeout=180s
    kubectl -n "$STORES_NS" rollout status deploy/otel-collector --timeout=180s
}

cmd_install() {
    log "helm install with strict-values.yaml (the migration hook runs first)"
    helm install "$RELEASE" "$ROOT/charts/automatos" -n "$NS" \
        -f "$ROOT/deploy/kind/strict-values.yaml" --wait --timeout 20m
}

# Waits for the probe namespace's default account: the dry run's Pods run under it.
prepare_probe_namespace() {
    label_namespace "$PROBE_NS" restricted
    for _ in $(seq 1 30); do
        kubectl -n "$PROBE_NS" get serviceaccount default >/dev/null 2>&1 && return 0
        sleep 1
    done
    echo "the namespace $PROBE_NS has no default account after 30 s" >&2
    return 1
}

# Every object the release made, the migration Job (a hook) included, as kubectl's JSON.
release_objects() {
    { helm get manifest "$RELEASE" -n "$NS"; printf '\n---\n'; helm get hooks "$RELEASE" -n "$NS"; } \
        | kubectl create --dry-run=client -o json -f -
}

# A refused pod fails the check; the refusal's violations are listed one per line.
probe_one() {  # NAME POD-JSON
    local name="$1" answer
    if answer="$(printf '%s' "$2" | kubectl -n "$PROBE_NS" create --dry-run=server -f - 2>&1)"; then
        echo "  ✓ $name: admitted under restricted"
        return 0
    fi
    echo "  ✗ $name: refused under restricted: $answer"
    python3 "$POD_SPECS" violations <<<"$answer" | sed 's/^/      /' || true
    return 1
}

check_restricted() {  # OBJECTS-JSON
    log "Every pod the release makes, created as a dry run in $PROBE_NS (enforces restricted)"
    prepare_probe_namespace || return 1
    local failures=0 seen=() name pod expected pods
    pods="$(python3 "$POD_SPECS" <<<"$1")" || { echo "  ✗ the release's pods could not be read (above)"; return 1; }
    while IFS=$'\t' read -r name pod; do
        seen+=("$name")
        probe_one "$name" "$pod" || failures=$((failures + 1))
    done <<<"$pods"
    for expected in "${EXPECTED_PODS[@]}"; do
        printf '%s\n' "${seen[@]}" | grep -qx "$expected" || { echo "  ✗ $expected: not in the release"; failures=$((failures + 1)); }
    done
    return "$failures"
}

# From the specs: every container and init container of every pod, the migration Job's
# included (its pod is gone once the hook succeeds), sets readOnlyRootFilesystem: true.
check_read_only_spec() {  # OBJECTS-JSON
    log "Every container and init container of every pod the release makes has a read-only root (its spec)"
    local writable line
    if writable="$(python3 "$POD_SPECS" read-only-roots <<<"$1")"; then
        echo "  ✓ every one sets readOnlyRootFilesystem: true"
        return 0
    fi
    [ -n "$writable" ] || { echo "  ✗ the release's pods could not be read (above)"; return 1; }
    while read -r line; do
        echo "  ✗ $line: readOnlyRootFilesystem is not true"
    done <<<"$writable"
    return 1
}

# Runs a command in a running component, in that component's namespace: COMPONENT ARGS...
in_component() {
    local component="$1"
    shift
    kubectl -n "${COMPONENT_NS[$component]}" exec "deploy/$RELEASE-$component" -- "$@"
}

# In each running pod: the root refuses a write, and the scratch /tmp takes one.
check_read_only_root() {
    log "Every running container's root file system refuses a write; its scratch volumes take one"
    local failures=0 component file answer
    for component in "${!WRITABLE_ON_A_WRITABLE_ROOT[@]}"; do
        file="${WRITABLE_ON_A_WRITABLE_ROOT[$component]}"
        if answer="$(in_component "$component" sh -c ": >> '$file'" 2>&1)"; then
            echo "  ✗ $component: opened $file for writing"; failures=$((failures + 1))
        elif grep -qi 'read-only file system' <<<"$answer"; then
            echo "  ✓ $component: its root file system is read-only ($file)"
        else
            echo "  ✗ $component: $file refused, but not as read-only: $answer"; failures=$((failures + 1))
        fi
    done
    for component in "${SCRATCH_TMP[@]}"; do
        if in_component "$component" sh -c 'touch /tmp/.scratch-probe && rm /tmp/.scratch-probe' >/dev/null 2>&1; then
            echo "  ✓ $component: /tmp takes a write"
        else
            echo "  ✗ $component: cannot write /tmp"; failures=$((failures + 1))
        fi
    done
    return "$failures"
}

# PRD-280 US-201 and US-202: the worker runs as uid 1000 in its own namespace, writes its
# volume without having re-owned it, and the API reads what it wrote through its own claim.
check_worker_start() {
    log "The worker runs as uid 1000 in $WORKER_NS, and the API reads the files it writes"
    local failures=0 uid stamp seen
    uid="$(in_component worker id -u 2>&1)" || uid="(exec failed: $uid)"
    if [ "$uid" = "$WORKER_UID" ]; then
        echo "  ✓ worker: runs as uid $uid"
    else
        echo "  ✗ worker: runs as uid $uid, not $WORKER_UID"; failures=$((failures + 1))
    fi
    stamp="strict-$(openssl rand -hex 8)"
    if ! in_component worker sh -c "echo '$stamp' > '$WORKSPACE_PROBE'" >/dev/null 2>&1; then
        echo "  ✗ worker: cannot write /workspaces"; return $((failures + 1))
    fi
    echo "  ✓ worker: writes /workspaces"
    seen="$(in_component api cat "$WORKSPACE_PROBE" 2>&1)" || true
    if [ "$seen" = "$stamp" ]; then
        echo "  ✓ api: reads the worker's file through its own claim, in $NS"
    else
        echo "  ✗ api: reads '$seen' at $WORKSPACE_PROBE, not the worker's '$stamp'"; failures=$((failures + 1))
    fi
    in_component worker rm -f "$WORKSPACE_PROBE" >/dev/null 2>&1 || true
    return "$failures"
}

# PRD-280 US-601: the memory store runs as uid 1000 on a read-only root, and the API reaches it
# at the address the chart gave it, with the key from the Secret; without the key it is refused.
check_qdrant() {
    log "The memory store runs as uid $QDRANT_UID on a read-only root, and requires the key the API sends"
    local failures=0 uid root answer
    uid="$(kubectl -n "$NS" exec "$QDRANT_POD" -- id -u 2>&1)" || uid="(exec failed: $uid)"
    if [ "$uid" = "$QDRANT_UID" ]; then
        echo "  ✓ qdrant: runs as uid $uid"
    else
        echo "  ✗ qdrant: runs as uid $uid, not $QDRANT_UID"; failures=$((failures + 1))
    fi
    root="$(kubectl -n "$NS" exec "$QDRANT_POD" -- cat /proc/mounts 2>/dev/null | awk '$2 == "/" { print $4 }')" || true
    if [[ ",$root," == *,ro,* ]]; then
        echo "  ✓ qdrant: its root file system is mounted read-only ($root)"
    else
        echo "  ✗ qdrant: its root file system is mounted '$root', not read-only"; failures=$((failures + 1))
    fi
    answer="$(in_component api python -c "$QDRANT_ASK" 2>&1)" || answer="(exec failed: $answer)"
    if [ "$answer" = "401 200" ]; then
        echo "  ✓ api: reaches the store with its key (200); without the key the store refuses (401)"
    else
        echo "  ✗ api: asked the store without and with its key: '$answer', not '401 200'"; failures=$((failures + 1))
    fi
    return "$failures"
}

# PRD-280 US-601: the store's write paths in use: its disk and its snapshot scratch volume.
check_qdrant_writes() {
    log "The memory store writes, snapshots and deletes, asked from the API's pod with its key"
    local answer
    if answer="$(in_component api python -c "$QDRANT_WRITES" 2>&1)"; then
        sed 's/^/  ✓ qdrant: /' <<<"$answer"
        return 0
    fi
    sed 's/^/  ✗ qdrant: /' <<<"$answer"
    return 1
}

cmd_check() {
    local failures=0 objects
    # Read first, so a failure to read the release stops here with helm's or kubectl's error.
    objects="$(release_objects)" || { log "Could not read the release's objects (error above)"; return 1; }
    check_restricted "$objects" || failures=$((failures + $?))
    check_read_only_spec "$objects" || failures=$((failures + $?))
    check_read_only_root || failures=$((failures + $?))
    check_worker_start || failures=$((failures + $?))
    check_qdrant || failures=$((failures + $?))
    check_qdrant_writes || failures=$((failures + $?))
    [ "$failures" -eq 0 ] || { log "$failures check(s) failed"; return 1; }
    log "Every check passed"
}

# The API's running pods: "<pod IP> <pod name>", one per line.
api_pods() {
    kubectl -n "$NS" get pods -l app.kubernetes.io/component=api --field-selector=status.phase=Running \
        -o jsonpath='{range .items[*]}{.status.podIP}{" "}{.metadata.name}{"\n"}{end}'
}

# The pod whose session holds the scheduler lock, by its address in PostgreSQL; empty when none does.
scheduler_pod() {
    local address
    address="$(kubectl -n "$STORES_NS" exec deploy/postgres -- psql -U postgres -d orchestrator_db -Atc \
        "SELECT host(a.client_addr) FROM pg_locks l JOIN pg_stat_activity a ON a.pid = l.pid
         WHERE l.locktype = 'advisory' AND l.granted AND l.classid = 0 AND l.objid = $SCHEDULER_LOCK_KEY")" || return 0
    [ -n "$address" ] || return 0
    api_pods | awk -v address="$address" '$1 == address { print $2 }'
}

# Each of the two folders the API keeps files in, written by one replica and read by the other.
check_shared_files() {  # WRITER READER
    local failures=0 setting stamp seen
    for setting in DOCUMENT_UPLOAD_DIR DOCUMENT_STORAGE_DIR; do
        stamp="replica-$(openssl rand -hex 8)"
        kubectl -n "$NS" exec "$1" -- sh -c "mkdir -p \"\$$setting\" && echo '$stamp' > \"\$$setting/.replica-probe\"" || true
        seen="$(kubectl -n "$NS" exec "$2" -- sh -c "cat \"\$$setting/.replica-probe\"" 2>&1)" || true
        if [ "$seen" = "$stamp" ]; then
            echo "  ✓ $setting: $2 reads what $1 wrote"
        else
            echo "  ✗ $setting: $2 reads '$seen', not what $1 wrote"; failures=$((failures + 1))
        fi
        kubectl -n "$NS" exec "$1" -- sh -c "rm -f \"\$$setting/.replica-probe\"" >/dev/null 2>&1 || true
    done
    return "$failures"
}

# From a pod's log: it took the lock and started the scheduled services.
runs_the_scheduler() {  # POD
    [[ "$(kubectl -n "$NS" logs "$1")" == *'this process holds the scheduler lock and runs the scheduler'* ]]
}

# From a pod's log: it found the lock taken when it started. A log that can't be read says neither.
waits_for_the_scheduler() {  # POD
    [[ "$(kubectl -n "$NS" logs "$1")" == *'another process holds the scheduler lock; this one waits to take over'* ]]
}

# The holder started the scheduled services; the other says it waits, and started none.
check_one_scheduler() {  # HOLDER OTHER
    local failures=0
    if runs_the_scheduler "$1"; then
        echo "  ✓ $1: runs the schedules"
    else
        echo "  ✗ $1: holds the lock, and its log does not say it runs the scheduler"; failures=$((failures + 1))
    fi
    if runs_the_scheduler "$2"; then
        echo "  ✗ $2: runs the schedules too"; failures=$((failures + 1))
    elif waits_for_the_scheduler "$2"; then
        echo "  ✓ $2: waits to take over"
    else
        echo "  ✗ $2: its log does not say it waits for the scheduler lock"; failures=$((failures + 1))
    fi
    return "$failures"
}

# Kills the holder and waits for the replica that was waiting to hold the lock and start the schedules.
# The node takes no new pod meanwhile: the killed pod's replacement could take the lock as it starts,
# which would say nothing about the one that was waiting.
check_takeover() {  # HOLDER OTHER
    local started holder="" took_over=1
    kubectl cordon -l kubernetes.io/os=linux >/dev/null
    started=$SECONDS
    kubectl -n "$NS" delete pod "$1" --grace-period=0 --force >/dev/null 2>&1
    while [ $((SECONDS - started)) -lt "$TAKEOVER_TIMEOUT_S" ]; do
        holder="$(scheduler_pod)"
        if [ "$holder" = "$2" ] && runs_the_scheduler "$2"; then
            echo "  ✓ $2: runs the schedules $((SECONDS - started)) s after $1 was killed"
            took_over=0
            break
        fi
        sleep 1
    done
    kubectl uncordon -l kubernetes.io/os=linux >/dev/null
    [ "$took_over" -eq 0 ] || echo "  ✗ $2 does not run the schedules ${TAKEOVER_TIMEOUT_S} s after $1 was killed (the lock's holder: '${holder:-none}')"
    return "$took_over"
}

cmd_replicas() {
    local failures=0 holder other
    log "The API raised to two replicas"
    helm upgrade "$RELEASE" "$ROOT/charts/automatos" -n "$NS" \
        -f "$ROOT/deploy/kind/strict-values.yaml" --set api.replicas=2 --wait --timeout 15m
    kubectl -n "$NS" rollout status "deploy/$RELEASE-api" --timeout=300s
    holder="$(scheduler_pod)"
    other="$(api_pods | awk -v holder="$holder" '$2 != holder { print $2 }' | head -n 1)"
    [ -n "$holder" ] && [ -n "$other" ] || { log "Not two API pods with one holding the scheduler lock: $(api_pods)"; return 1; }
    log "Two replicas, one data volume, one scheduler"
    check_shared_files "$holder" "$other" || failures=$((failures + $?))
    check_shared_files "$other" "$holder" || failures=$((failures + $?))
    check_one_scheduler "$holder" "$other" || failures=$((failures + $?))
    log "The replica that runs the schedules is killed"
    check_takeover "$holder" "$other" || failures=$((failures + $?))
    kubectl -n "$NS" rollout status "deploy/$RELEASE-api" --timeout=300s || failures=$((failures + 1))
    [ "$failures" -eq 0 ] || {
        kubectl -n "$NS" logs -l app.kubernetes.io/component=api --prefix --tail=80 || true
        log "$failures replica check(s) failed"; return 1
    }
    log "Every replica check passed (one node: the loss of a machine is not shown here)"
}

# The enterprise edition's objects, rendered (hooks included) with the lane's values and the
# enterprise values over them, as kubectl's JSON. Nothing is installed.
enterprise_objects() {
    helm template "$RELEASE" "$ROOT/charts/automatos" -n "$NS" \
        -f "$ROOT/deploy/kind/strict-values.yaml" -f "$ENTERPRISE_VALUES" \
        | kubectl create --dry-run=client -o json -f -
}

# Creates the enterprise web pod for real in the probe namespace, from its render's spec, and
# waits for its readiness probe (the chart's own) to pass: OBJECTS-JSON.
start_enterprise_web() {
    log "The enterprise web image built in this run, started in $PROBE_NS as the chart renders it"
    local pod
    pod="$(python3 "$POD_SPECS" <<<"$1" | awk -F '\t' -v name="$ENTERPRISE_WEB" '$1 == name { print $2 }')"
    [ -n "$pod" ] || { echo "  ✗ the enterprise render has no $ENTERPRISE_WEB"; return 1; }
    kubectl -n "$PROBE_NS" delete pod "$ENTERPRISE_WEB" --ignore-not-found --wait >/dev/null
    if ! printf '%s' "$pod" | kubectl -n "$PROBE_NS" create -f - >/dev/null; then
        echo "  ✗ $ENTERPRISE_WEB: refused (above)"; return 1
    fi
    if ! kubectl -n "$PROBE_NS" wait --for=condition=Ready "pod/$ENTERPRISE_WEB" --timeout="$ENTERPRISE_READY_TIMEOUT" >/dev/null; then
        echo "  ✗ $ENTERPRISE_WEB: not ready after $ENTERPRISE_READY_TIMEOUT"
        kubectl -n "$PROBE_NS" logs "pod/$ENTERPRISE_WEB" --tail=80 || true
        return 1
    fi
    echo "  ✓ $ENTERPRISE_WEB: admitted under restricted, started, and ready (the chart's readiness probe on /)"
}

# The running enterprise web server: a page with no session goes to sign in, and the sign-in
# page's policy names the media origin the pod was started with.
check_enterprise_web_answers() {
    local failures=0 page sign_in
    page="$(kubectl -n "$PROBE_NS" exec "$ENTERPRISE_WEB" -- node -e "$ANSWER_JS" / 2>&1)" || page="0"
    sign_in="$(kubectl -n "$PROBE_NS" exec "$ENTERPRISE_WEB" -- node -e "$ANSWER_JS" /sign-in 2>&1)" || sign_in="0"
    if [ "${page%% *}" = 307 ]; then
        echo "  ✓ $ENTERPRISE_WEB: / with no session is sent to sign in (307)"
    else
        echo "  ✗ $ENTERPRISE_WEB: / answered ${page%% *}, not 307"; failures=$((failures + 1))
    fi
    if [ "${sign_in%% *}" != 200 ]; then
        echo "  ✗ $ENTERPRISE_WEB: /sign-in answered ${sign_in%% *}, not 200"; failures=$((failures + 1))
    elif grep -qF "$ENTERPRISE_MEDIA_ORIGIN" <<<"$sign_in"; then
        echo "  ✓ $ENTERPRISE_WEB: /sign-in answers 200, its policy naming $ENTERPRISE_MEDIA_ORIGIN (MEDIA_ORIGINS)"
    else
        echo "  ✗ $ENTERPRISE_WEB: /sign-in's policy does not name $ENTERPRISE_MEDIA_ORIGIN"; failures=$((failures + 1))
    fi
    return "$failures"
}

cmd_enterprise() {
    local failures=0 objects
    log "The enterprise edition, rendered with the lane's values and $(basename "$ENTERPRISE_VALUES")"
    objects="$(enterprise_objects)" || { log "Could not render the enterprise edition (error above)"; return 1; }
    check_restricted "$objects" || failures=$((failures + $?))
    check_read_only_spec "$objects" || failures=$((failures + $?))
    if start_enterprise_web "$objects"; then
        check_enterprise_web_answers || failures=$((failures + $?))
    else
        failures=$((failures + 1))
    fi
    [ "$failures" -eq 0 ] || { log "$failures enterprise check(s) failed"; return 1; }
    log "Every enterprise check passed (no sign-in: no identity provider runs here)"
}

diagnose_namespace() {  # NAMESPACE COMPONENT...
    local namespace="$1" component target
    shift
    kubectl -n "$namespace" get events --sort-by=.lastTimestamp | tail -n 60 || true
    kubectl -n "$namespace" describe pods || true
    kubectl -n "$namespace" get pvc || true
    for component in "$@"; do
        for target in "job/$RELEASE-$component" "deploy/$RELEASE-$component" "statefulset/$RELEASE-$component"; do
            kubectl -n "$namespace" get "$target" >/dev/null 2>&1 || continue
            log "Logs: $namespace/$target"
            kubectl -n "$namespace" logs "$target" --all-containers --tail=80 || true
            log "Logs: $namespace/$target, the run before its last restart (a crash loop's last crash)"
            kubectl -n "$namespace" logs "$target" --all-containers --previous --tail=80 || true
        done
    done
}

cmd_diagnostics() {
    log "Diagnostics"
    kubectl get pods -A -o wide || true
    kubectl get pv || true
    diagnose_namespace "$NS" migrate api frontend qdrant
    diagnose_namespace "$WORKER_NS" worker
    if kubectl -n "$PROBE_NS" get pod "$ENTERPRISE_WEB" >/dev/null 2>&1; then
        log "The enterprise web pod in $PROBE_NS"
        kubectl -n "$PROBE_NS" describe pod "$ENTERPRISE_WEB" || true
        kubectl -n "$PROBE_NS" logs "pod/$ENTERPRISE_WEB" --tail=80 || true
    fi
}

case "${1:-}" in
    prepare) cmd_prepare ;;
    install) cmd_install ;;
    check) cmd_check ;;
    replicas) cmd_replicas ;;
    enterprise) cmd_enterprise ;;
    diagnostics) cmd_diagnostics ;;
    *) sed -n '2,47p' "$0"; exit 2 ;;
esac
