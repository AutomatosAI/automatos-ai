#!/usr/bin/env bash
# =============================================================================
# The enterprise edition on one machine: a kind cluster to test on day to day.
#
#   enterprise.sh up [VERSION]       make the cluster and install Automatos
#   enterprise.sh upgrade VERSION    move the install to another version
#   enterprise.sh module             add the War Room module, its reader and a demo app
#   enterprise.sh test               sign in, and check what is installed
#   enterprise.sh expose | unexpose  https on this machine's tailnet (tailscale serve)
#   enterprise.sh stop | start       free the memory, keep the data
#   enterprise.sh status             pods, and what the cluster uses
#   enterprise.sh passwords          where to sign in, and as whom
#   enterprise.sh down               delete the cluster AND its data and passwords
#
# VERSION is a release (0.20.0: its published chart and images; the newest when left out) or
# an image tag such as edge or sha-1a2b3c4, installed with this checkout's chart.
#
# Needs: docker, kind, kubectl, helm, openssl, python3, curl. README.md has the rest.
# Env:   AUTOMATOS_HOST       the install's host name, fixed at the first `up`
#                             (automatos.localhost; for `expose`, this machine's tailnet name)
#        KIND_CPUS, KIND_MEMORY   the most the whole cluster may use (4, 10g)
#        MODULE_VERSION       the War Room release `module` adds (0.2.0)
#        ENTERPRISE_STATE     where the passwords, certificate and kubeconfig are kept
# TEST ONLY: one node, throwaway stores, a private certificate.
# =============================================================================
# shellcheck disable=SC2329  # the functions are called by name, from main
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
CLUSTER=automatos-enterprise
NODE="$CLUSTER-control-plane"
NODE_IMAGE=kindest/node:v1.37.0@sha256:a1ed56cfb0e7b93589bdf97c8cd566405a265939e3620fc4f5de89adff580ae5
NS=automatos
WORKER_NS=automatos-worker
STORES_NS=automatos-stores
EDGE_NS=automatos-edge
RELEASE=automatos
REGISTRY=ghcr.io
OWNER=automatosai
STATE="${ENTERPRISE_STATE:-${XDG_STATE_HOME:-$HOME/.local/state}/automatos-kind-enterprise}"
SECRETS="$STATE/secrets"
CPUS="${KIND_CPUS:-4}"
MEMORY="${KIND_MEMORY:-10g}"
MODULE_ID=automatos.war-room
MODULE_NS=automatos-m-automatos-war-room
MODULE_VERSION="${MODULE_VERSION:-0.2.0}"
READER_IMAGE=automatos-enterprise-cluster-reader
APP_PORT=9443
SIGN_IN_PORT=9444
FILES_PORT=9445
# strict-workspaces.yaml's folder on the node, for the two agent-files claims.
SHARED_FOLDER=/var/lib/automatos-ci/workspaces
export KUBECONFIG="$STATE/kubeconfig"

log() { printf '\n==> %s\n' "$*"; }
die() { printf 'enterprise.sh: %s\n' "$*" >&2; exit 1; }

cluster_exists() { grep -qx "$CLUSTER" <<<"$(kind get clusters 2>/dev/null)"; }
need_cluster() { cluster_exists || die "there is no install here: run '$0 up' first"; need_own_cluster; }
# The cluster's name is fixed, so a second folder would put its own passwords on the first one's
# cluster, or delete it. $STATE/node says which cluster this folder made.
node_id() { docker inspect -f '{{.Id}}' "$NODE"; }
need_own_cluster() {
    [ -s "$STATE/node" ] && [ "$(cat "$STATE/node")" = "$(node_id)" ] ||
        die "the cluster $CLUSTER was not made from $STATE: set ENTERPRISE_STATE to the folder it was made from"
}
host() { cat "$STATE/host"; }

# ---- what one install alone has, kept in $STATE -----------------------------

# keep NAMESPACE SECRET KEY VALUE: writes the value once; a second run keeps the first.
keep() {
    local file="$SECRETS/$1/$2/$3"
    [ -s "$file" ] && return 0
    mkdir -p "$(dirname "$file")"
    printf '%s' "$4" > "$file"
}
kept() { cat "$SECRETS/$1/$2/$3"; }
random() { openssl rand -hex "${1:-24}"; }

make_state() {
    umask 077
    # `down` deletes what is in here, so it is never a folder that already holds something else.
    [ -s "$STATE/host" ] || [ -z "$(ls -A "$STATE" 2>/dev/null)" ] || die "$STATE is not empty and is not an install's: name another folder"
    mkdir -p "$STATE"
    local wanted="${AUTOMATOS_HOST:-}"
    [ -s "$STATE/host" ] || printf '%s' "${wanted:-automatos.localhost}" > "$STATE/host"
    [ -z "$wanted" ] || [ "$wanted" = "$(host)" ] ||
        die "this install is $(host); its certificate and sign-in are made for that name. '$0 down' first to change it"
    mkdir -p "$SECRETS" "$STATE/tls"
}

make_certificate() {
    [ -s "$STATE/tls/tls.crt" ] && return 0
    log "A private certificate authority, and a certificate for $(host) and the database"
    (
        cd "$STATE/tls"
        openssl req -x509 -newkey rsa:2048 -nodes -days 825 -subj "/CN=Automatos test install CA" \
            -keyout ca.key -out ca.crt 2>/dev/null
        openssl req -newkey rsa:2048 -nodes -subj "/CN=automatos-test-install" \
            -keyout tls.key -out tls.csr 2>/dev/null
        openssl x509 -req -in tls.csr -CA ca.crt -CAkey ca.key -CAcreateserial -days 825 -out tls.crt \
            -extfile <(printf 'basicConstraints=CA:FALSE\nextendedKeyUsage=serverAuth\nsubjectAltName=DNS:%s,DNS:localhost,DNS:postgres.%s.svc.cluster.local' \
                "$(host)" "$STORES_NS") 2>/dev/null
        rm tls.csr
    )
}

make_passwords() {
    local database redis
    keep "$STORES_NS" postgres POSTGRES_PASSWORD "$(random)"
    keep "$STORES_NS" postgres APP_PASSWORD "$(random)"
    keep "$STORES_NS" redis REDIS_PASSWORD "$(random)"
    keep "$STORES_NS" minio MINIO_ROOT_USER "automatos-$(random 4)"
    keep "$STORES_NS" minio MINIO_ROOT_PASSWORD "$(random)"
    keep "$EDGE_NS" keycloak KC_HOSTNAME "https://$(host):$SIGN_IN_PORT"
    keep "$EDGE_NS" keycloak KC_BOOTSTRAP_ADMIN_USERNAME console
    keep "$EDGE_NS" keycloak KC_BOOTSTRAP_ADMIN_PASSWORD "$(random 12)"
    keep people admin password "$(random 12)"
    keep people member password "$(random 12)"

    database="postgresql://automatos:$(kept "$STORES_NS" postgres APP_PASSWORD)@postgres.$STORES_NS.svc.cluster.local:5432/automatos"
    redis="redis://:$(kept "$STORES_NS" redis REDIS_PASSWORD)@redis.$STORES_NS.svc.cluster.local:6379/0"
    keep "$NS" automatos-secrets DATABASE_URL "$database"
    keep "$NS" automatos-secrets REDIS_URL "$redis"
    keep "$NS" automatos-secrets API_KEY "$(random)"
    keep "$NS" automatos-secrets AUDIT_SIGNING_KEY "$(random 32)"
    keep "$NS" automatos-secrets QDRANT_API_KEY "$(random)"
    keep "$NS" automatos-secrets OIDC_CLIENT_SECRET "$(random)"
    keep "$NS" automatos-secrets WORKER_INTERNAL_TOKEN "$(random)"
    keep "$NS" automatos-secrets CREDENTIAL_ENCRYPTION_KEY "$(openssl rand -base64 32 | tr '+/' '-_')"
    keep "$NS" automatos-secrets AWS_ACCESS_KEY_ID "$(kept "$STORES_NS" minio MINIO_ROOT_USER)"
    keep "$NS" automatos-secrets AWS_SECRET_ACCESS_KEY "$(kept "$STORES_NS" minio MINIO_ROOT_PASSWORD)"
    keep "$WORKER_NS" automatos-worker-secrets DATABASE_URL "$database"
    keep "$WORKER_NS" automatos-worker-secrets REDIS_URL "$redis"
    keep "$WORKER_NS" automatos-worker-secrets WORKER_INTERNAL_TOKEN "$(kept "$NS" automatos-secrets WORKER_INTERNAL_TOKEN)"
}

# The Keycloak realm: Automatos's client as docs/authentication-multi-tenancy/
# enterprise-sign-in-keycloak.md registers it, the install's first admin, and a second person
# with no role yet, to invite and to test roles with.
make_realm() {
    mkdir -p "$SECRETS/$EDGE_NS/keycloak-realm"
    APP="$(app_address)" CLIENT_SECRET="$(kept "$NS" automatos-secrets OIDC_CLIENT_SECRET)" \
        ADMIN="$(kept people admin password)" MEMBER="$(kept people member password)" \
        python3 - > "$SECRETS/$EDGE_NS/keycloak-realm/realm.json" <<'PY'
import json, os, sys
app = os.environ["APP"]
def person(name, first, password):
    return {"username": name, "enabled": True, "email": f"{name}@example.test", "emailVerified": True,
            "firstName": first, "lastName": "Test", "requiredActions": [],
            "credentials": [{"type": "password", "value": password, "temporary": False}]}
json.dump({
    "realm": "automatos", "displayName": "Automatos AI", "loginTheme": "automatos",
    "enabled": True, "sslRequired": "all",
    "clients": [{
        "clientId": "automatos", "enabled": True, "protocol": "openid-connect", "publicClient": False,
        "clientAuthenticatorType": "client-secret", "secret": os.environ["CLIENT_SECRET"],
        "standardFlowEnabled": True, "directAccessGrantsEnabled": False, "implicitFlowEnabled": False,
        "redirectUris": [app + "/api/v1/auth/oidc/callback"],
        "attributes": {"pkce.code.challenge.method": "S256", "post.logout.redirect.uris": app + "/sign-in"},
    }],
    "users": [person("admin", "Admin", os.environ["ADMIN"]), person("member", "Member", os.environ["MEMBER"])],
}, sys.stdout)
PY
}

app_address() { printf 'https://%s:%s' "$(host)" "$APP_PORT"; }

# The chart's values that are this install's own, over values.yaml.
make_values() {
    cat > "$STATE/values.yaml" <<YAML
edition:
  enterprise:
    publicUrl: $(app_address)
    bootstrapAdmins: email:admin@example.test
    oidc:
      issuer: https://$(host):$SIGN_IN_PORT/realms/automatos
frontend:
  mediaOrigins: https://$(host):$FILES_PORT
config:
  S3_PUBLIC_ENDPOINT_URL: https://$(host):$FILES_PORT
YAML
}

# ---- the cluster ------------------------------------------------------------

# kind gives the node 30 seconds to boot and deletes it if it has not: on a busy machine a second
# or third try gets there.
make_node() {
    local try
    for try in 1 2 3; do
        kind create cluster --name "$CLUSTER" --image "$NODE_IMAGE" --config "$HERE/cluster.yaml" \
            --kubeconfig "$KUBECONFIG" --wait 180s && return 0
        log "kind could not start the node (try $try of 3)"
    done
    return 1
}

create_cluster() {
    if cluster_exists; then
        log "Cluster $CLUSTER exists; using it"
        docker start "$NODE" >/dev/null
        kind export kubeconfig --name "$CLUSTER" --kubeconfig "$KUBECONFIG" >/dev/null 2>&1
    else
        log "Creating kind cluster $CLUSTER"
        make_node || die "no cluster: see kind's own message above"
        node_id > "$STATE/node"
    fi
    log "The cluster may use $CPUS CPUs and $MEMORY of memory, no more"
    docker update --cpus "$CPUS" --memory "$MEMORY" --memory-swap "$MEMORY" "$NODE" >/dev/null
    wait_for_node
}

wait_for_node() {
    local end=$((SECONDS + 300))
    until kubectl wait --for=condition=Ready node --all --timeout=60s >/dev/null 2>&1; do
        [ "$SECONDS" -lt "$end" ] || die "the cluster's node did not become ready"
        sleep 2
    done
}

# secrets NAMESPACE: every Secret kept for it, from files, so no value is in a process's arguments.
apply_secrets() {
    local folder
    for folder in "$SECRETS/$1"/*/; do
        kubectl -n "$1" create secret generic "$(basename "$folder")" --from-file="$folder" \
            --dry-run=client -o yaml | kubectl apply --server-side --force-conflicts -f - >/dev/null
    done
}

apply_certificate() {
    local namespace
    for namespace in "$STORES_NS" "$EDGE_NS"; do
        kubectl -n "$namespace" create secret tls install-tls --cert="$STATE/tls/tls.crt" --key="$STATE/tls/tls.key" \
            --dry-run=client -o yaml | kubectl apply -f - >/dev/null
    done
    for namespace in "$NS" "$WORKER_NS"; do
        kubectl -n "$namespace" create configmap install-ca --from-file=ca.crt="$STATE/tls/ca.crt" \
            --dry-run=client -o yaml | kubectl apply -f - >/dev/null
    done
}

# The look of Keycloak's login page, with the web app's own font files.
apply_sign_in_page() {
    local fonts="$ROOT/frontend/app/fonts/core"
    kubectl -n "$EDGE_NS" create configmap keycloak-sign-in --from-file="$HERE/sign-in" \
        --from-file="$fonts/newsreader-latin-500-normal.woff2" --from-file="$fonts/geist-latin-wght-normal.woff2" \
        --dry-run=client -o yaml | kubectl apply --server-side --force-conflicts -f - >/dev/null
}

# Inside the cluster the install's host name is the gateway, so the API reaches Keycloak at the
# address the browser is sent to.
point_host_at_gateway() {
    local rule corefile
    rule="rewrite name exact $(host) gateway.$EDGE_NS.svc.cluster.local"
    corefile="$(kubectl -n kube-system get configmap coredns -o jsonpath='{.data.Corefile}')"
    grep -qF "$rule" <<<"$corefile" && return 0
    log "CoreDNS answers $(host) with the gateway"
    corefile="$(awk -v rule="    $rule" '{ print } $0 == ".:53 {" { print rule }' <<<"$corefile")"
    grep -qF "$rule" <<<"$corefile" || die "CoreDNS's Corefile is not the one kind makes: it has no line '.:53 {'"
    kubectl -n kube-system create configmap coredns --from-literal=Corefile="$corefile" \
        --dry-run=client -o yaml | kubectl apply --server-side --force-conflicts -f - >/dev/null
    kubectl -n kube-system rollout restart deploy/coredns >/dev/null
    kubectl -n kube-system rollout status deploy/coredns --timeout=120s >/dev/null
}

prepare_cluster() {
    local namespace
    log "Namespaces, secrets, stores, the gateway and Keycloak"
    kubectl apply -f "$HERE/namespaces.yaml" >/dev/null
    for namespace in "$NS" "$WORKER_NS" "$STORES_NS" "$EDGE_NS"; do apply_secrets "$namespace"; done
    apply_certificate
    apply_sign_in_page
    docker exec "$NODE" sh -c "mkdir -p '$SHARED_FOLDER' && chown 0:1000 '$SHARED_FOLDER' && chmod 2770 '$SHARED_FOLDER'"
    kubectl apply -f "$HERE/../strict-workspaces.yaml" -f "$HERE/stores.yaml" -f "$HERE/edge.yaml" >/dev/null
    point_host_at_gateway
    kubectl -n "$STORES_NS" rollout status statefulset/postgres --timeout=10m
    kubectl -n "$STORES_NS" rollout status deploy/redis --timeout=5m
    kubectl -n "$STORES_NS" rollout status deploy/minio --timeout=5m
    kubectl -n "$EDGE_NS" rollout status deploy/gateway --timeout=5m
    kubectl -n "$EDGE_NS" rollout status deploy/keycloak --timeout=10m
}

install_automatos() {  # [VERSION]
    local version="${1:-}" chart=("oci://$REGISTRY/$OWNER/charts/automatos") tags=() before
    if [[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+ ]]; then
        chart+=(--version "$version")
    elif [ -n "$version" ]; then
        chart=("$ROOT/charts/automatos")
        tags=(--set "api.image.tag=$version" --set "frontend.enterpriseImage.tag=$version" --set "worker.image.tag=$version")
    fi
    log "Automatos ${version:-(the newest release)}: migrations first, then the pods"
    before="$(generations)"
    if ! helm upgrade --install "$RELEASE" "${chart[@]}" -n "$NS" -f "$HERE/values.yaml" -f "$STATE/values.yaml" \
        ${tags[@]+"${tags[@]}"} --wait --timeout 40m; then
        diagnostics
        die "the install failed; the pods and logs are above. Run the same command again once it is fixed"
    fi
    [ ${#tags[@]} -eq 0 ] || restart_unchanged "$before"
}

# "NAMESPACE NAME GENERATION" for each Deployment of a published image. The generation goes up when
# Helm changes the Deployment, which restarts its pods.
generations() {
    local pod namespace
    for pod in api frontend worker; do
        namespace="$NS"
        [ "$pod" != worker ] || namespace="$WORKER_NS"
        printf '%s %s %s\n' "$namespace" "$RELEASE-$pod" \
            "$(kubectl -n "$namespace" get deploy "$RELEASE-$pod" --ignore-not-found -o jsonpath='{.metadata.generation}')"
    done
}

# A tag such as edge can name a newer image than last time while a Deployment reads the same, and then
# Helm restarts nothing: the old code would run on the database the migrations just moved.
restart_unchanged() {  # GENERATIONS-BEFORE
    local namespace name
    while read -r namespace name _; do
        log "Restarting $name, to run what the tag names now"
        kubectl -n "$namespace" rollout restart "deploy/$name" </dev/null >/dev/null
        kubectl -n "$namespace" rollout status "deploy/$name" --timeout=15m </dev/null
    done < <(grep -Fx "$1" <<<"$(generations)")
}

diagnostics() {
    kubectl get pods -A || true
    kubectl -n "$NS" get events --field-selector type=Warning --sort-by=.lastTimestamp | tail -15 || true
    kubectl -n "$NS" logs "job/$RELEASE-migrate" --tail=60 2>/dev/null || true
    kubectl -n "$NS" logs "deploy/$RELEASE-api" --tail=60 2>/dev/null || true
}

# ---- the module -------------------------------------------------------------

registry_token() { curl -fsS "https://$REGISTRY/token?service=$REGISTRY&scope=repository:$OWNER/$1:pull" | python3 -c 'import json, sys; print(json.load(sys.stdin)["token"])'; }

# The one file of a published module package, as a system admin downloads it.
fetch_package() {
    local repository="module-packages/$MODULE_ID" token digest
    token="$(registry_token "$repository")"
    digest="$(curl -fsS -H "Authorization: Bearer $token" -H "Accept: application/vnd.oci.image.manifest.v1+json" \
        "https://$REGISTRY/v2/$OWNER/$repository/manifests/$MODULE_VERSION" |
        python3 -c 'import json, sys; print(json.load(sys.stdin)["layers"][0]["digest"])')"
    curl -fsSL -H "Authorization: Bearer $token" -o "$STATE/package.json" "https://$REGISTRY/v2/$OWNER/$repository/blobs/$digest"
    [ "sha256:$(openssl dgst -sha256 -r "$STATE/package.json" | cut -d' ' -f1)" = "$digest" ] || die "the package's checksum is wrong"
}

image_digest() {  # REPOSITORY TAG
    local token
    token="$(registry_token "$1")"
    curl -fsSI -H "Authorization: Bearer $token" \
        -H "Accept: application/vnd.oci.image.index.v1+json, application/vnd.oci.image.manifest.v1+json" \
        "https://$REGISTRY/v2/$OWNER/$1/manifests/$2" | tr -d '\r' | awk 'tolower($1) == "docker-content-digest:" {print $2}'
}

# module.py in the API's pod, given the first admin's sign-in and, optionally, a package file and
# the file the module's key is kept in.
as_admin() {  # [PACKAGE-FILE KEY-FILE]
    APP="$(app_address)" PASSWORD="$(kept people admin password)" python3 -c '
import json, os, sys
package = key = None
if len(sys.argv) > 1:
    package = json.load(open(sys.argv[1], encoding="utf-8"))
    key = open(sys.argv[2], encoding="utf-8").read() if os.path.exists(sys.argv[2]) else None
json.dump({"app": os.environ["APP"], "username": "admin", "password": os.environ["PASSWORD"],
           "package": package, "key": key}, sys.stdout)
' "$@" | kubectl -n "$NS" exec -i "deploy/$RELEASE-api" -- \
        sh -c 'exec python3 -c "$1" "$OIDC_CA_BUNDLE_FILE"' sh "$(cat "$HERE/module.py")"
}

install_reader() {
    local image
    image="$(image_digest "$READER_IMAGE" "$MODULE_VERSION")"
    [ -n "$image" ] || die "no digest for $READER_IMAGE:$MODULE_VERSION"
    helm upgrade --install war-room "oci://$REGISTRY/$OWNER/charts/module-war-room" --version "$MODULE_VERSION" \
        -n "$MODULE_NS" --wait --timeout 5m -f - <<YAML
module: {id: $MODULE_ID, namespace: $MODULE_NS, environment: test, keySecret: module-key}
images:
  $READER_IMAGE: $REGISTRY/$OWNER/$READER_IMAGE@$image
readers:
  namespaces: [war-room-demo]
  layers:
    - {name: kube, kind: kube, toolset: toolsets/kube.json}
# Its health check starts a second Python in the pod and has 5 seconds: on a busy machine the
# chart's 0.2 CPU is too little for it, and the reader is restarted for ever.
resources:
  requests: {cpu: 20m, memory: 64Mi}
  limits: {cpu: "1", memory: 128Mi}
YAML
    kubectl -n "$MODULE_NS" rollout restart deploy/reader-kube >/dev/null  # it reads the key when it starts
    kubectl -n "$MODULE_NS" rollout status deploy/reader-kube --timeout=3m
}

# ---- the commands -----------------------------------------------------------

cmd_up() {
    ! cluster_exists || need_own_cluster
    make_state
    make_certificate
    make_passwords
    make_realm
    make_values
    create_cluster
    prepare_cluster
    install_automatos "$@"
    log "Installed. '$0 passwords' says where to sign in; '$0 module' adds the War Room"
}

cmd_upgrade() {
    need_cluster
    [ $# -eq 1 ] || die "upgrade needs a version"
    make_values
    install_automatos "$1"
}

cmd_module() {
    need_cluster
    log "$MODULE_ID $MODULE_VERSION: its package, added and switched on by the first admin"
    fetch_package
    umask 077
    local key="$SECRETS/$MODULE_NS/module-key/key"
    mkdir -p "$(dirname "$key")"
    as_admin "$STATE/package.json" "$key" | python3 -c 'import json, sys; print(json.load(sys.stdin)["key"], end="")' > "$STATE/key.new"
    mv "$STATE/key.new" "$key"
    apply_secrets "$MODULE_NS"
    log "The demo app, the reader's role and the reader"
    kubectl apply -f "$HERE/war-room.yaml" >/dev/null
    install_reader
}

check() {  # DESCRIPTION COMMAND...
    local description="$1"
    shift
    if "$@" >/dev/null 2>&1; then printf '  ok    %s\n' "$description"; else printf '  FAIL  %s\n' "$description"; FAILURES=$((FAILURES + 1)); fi
}
address_answers() {  # PORT PATH STATUS
    [ "$(curl -s --max-time 20 -o /dev/null -w '%{http_code}' --cacert "$STATE/tls/ca.crt" "https://localhost:$1$2")" = "$3" ]
}
released() { grep -q 'STATUS: deployed' <<<"$(helm -n "$1" status "$2")"; }

# What its liveness probe asks, in the 5 seconds and three tries the probe gives it: a reader that
# is always slower is running now and restarted in a minute.
reader_is_healthy() {
    local try start
    for try in 1 2 3; do
        start=$SECONDS
        kubectl -n "$MODULE_NS" exec deploy/reader-kube -- automatos-reader healthy --max-age 60 &&
            [ $((SECONDS - start)) -le 5 ] && return 0
        echo "try $try: not healthy within 5 seconds"
    done
    return 1
}

cmd_test() {
    need_cluster
    FAILURES=0
    log "Checks"
    check "Automatos is deployed" released "$NS" "$RELEASE"
    check "the web app answers through the gateway" address_answers "$APP_PORT" /sign-in 200
    check "the API refuses a caller who has not signed in" address_answers "$APP_PORT" /api/modules 401
    check "Keycloak answers through the gateway" address_answers "$SIGN_IN_PORT" /realms/automatos/.well-known/openid-configuration 200
    check "the file store answers through the gateway" address_answers "$FILES_PORT" /minio/health/live 200
    check "the first admin signs in through Keycloak" as_admin
    if helm -n "$MODULE_NS" status war-room >/dev/null 2>&1; then
        check "the War Room's reader reaches the API with its key" reader_is_healthy
    fi
    [ "$FAILURES" -eq 0 ] || die "$FAILURES check(s) failed"
}

# The certificate behind it is this install's own; the one a browser sees is the tailnet's.
TAILNET_TARGET=https+insecure://localhost

cmd_expose() {
    need_cluster
    command -v tailscale >/dev/null || die "tailscale is not installed"
    local port machine refused=()
    machine="$(tailscale status --peers=false --json | python3 -c 'import json, sys; print(json.load(sys.stdin)["Self"]["DNSName"].rstrip("."))')"
    [ "$machine" = "$(host)" ] ||
        die "this install is $(host), and the tailnet knows this machine as $machine: '$0 down', then AUTOMATOS_HOST=$machine '$0 up'"
    for port in "$APP_PORT" "$SIGN_IN_PORT" "$FILES_PORT"; do
        tailscale serve --bg --https="$port" "$TAILNET_TARGET:$port" >/dev/null 2>&1 ||
            refused+=("tailscale serve --bg --https=$port $TAILNET_TARGET:$port")
    done
    if [ ${#refused[@]} -gt 0 ]; then
        printf '%s\n' "Tailscale refused this user. As root, run:" "${refused[@]}" >&2
        exit 1
    fi
    log "On the tailnet only: $(app_address)"
}

# The ports of ours the tailnet is sent to, one to a line. One that goes anywhere else is not ours.
exposed() {
    command -v tailscale >/dev/null || return 0
    tailscale serve status --json 2>/dev/null | python3 -c '
import json, sys
target, ports = sys.argv[1], sys.argv[2:]
served = json.loads(sys.stdin.read().strip() or "{}").get("Web") or {}
sent = {(address.rsplit(":", 1)[1], handler.get("Proxy"))
        for address, site in served.items() for handler in (site.get("Handlers") or {}).values()}
print("\n".join(port for port in ports if (port, target + ":" + port) in sent))
' "$TAILNET_TARGET" "$APP_PORT" "$SIGN_IN_PORT" "$FILES_PORT"
}

cmd_unexpose() {
    local port ports refused=()
    if ! ports="$(exposed)"; then
        printf '%s\n' "Tailscale did not say what it serves. Look with: tailscale serve status" >&2
        return 1
    fi
    for port in $ports; do
        tailscale serve --https="$port" off >/dev/null 2>&1 || refused+=("tailscale serve --https=$port off")
    done
    [ ${#refused[@]} -eq 0 ] && return 0
    # Whatever listens on these ports next would be on the tailnet, under this machine's name.
    printf '%s\n' "The tailnet is still sent to this install's ports, and Tailscale refused this user. As root, run:" "${refused[@]}" >&2
    return 1
}

cmd_stop() {
    need_cluster
    # Docker kills a kind node however long it waits for one; PostgreSQL recovers from its log.
    docker stop "$NODE" >/dev/null
    log "Stopped; the data is kept"
    [ -z "$(exposed)" ] ||
        printf '%s\n' "The tailnet is still sent to its ports, for the next start. If anyone else uses this machine: '$0 unexpose'"
}

cmd_status() {
    need_cluster
    docker stats --no-stream --format '{{.Name}}: {{.CPUPerc}} CPU, {{.MemUsage}}' "$NODE"
    helm list -A
    kubectl get pods -A --field-selector metadata.namespace!=kube-system
}

cmd_passwords() {
    [ -s "$STATE/host" ] || die "there is no install here"
    cat <<TEXT
Automatos   $(app_address)
  the first admin      admin@example.test    username admin    password $(kept people admin password)
  a person, no role    member@example.test   username member   password $(kept people member password)
Keycloak    https://$(host):$SIGN_IN_PORT/admin
  its console          username $(kept "$EDGE_NS" keycloak KC_BOOTSTRAP_ADMIN_USERNAME)   password $(kept "$EDGE_NS" keycloak KC_BOOTSTRAP_ADMIN_PASSWORD)
TEXT
}

cmd_start() {
    need_cluster
    docker start "$NODE" >/dev/null
    log "Started; waiting for Automatos"
    wait_for_node
    # Its own addresses, not the Deployments' conditions: those still say what was true at the stop,
    # and Available is also true of a Deployment that may be short of its one pod.
    local end=$((SECONDS + 900))
    until address_answers "$APP_PORT" /sign-in 200 && address_answers "$APP_PORT" /api/modules 401 &&
        address_answers "$SIGN_IN_PORT" /realms/automatos/.well-known/openid-configuration 200; do
        [ "$SECONDS" -lt "$end" ] || die "Automatos did not answer within 15 minutes; see '$0 status'"
        sleep 5
    done
    log "It answers at $(app_address)"
}

cmd_down() {
    [ -s "$STATE/host" ] || die "there is no install's folder at $STATE"
    ! cluster_exists || need_own_cluster
    log "Deleting $CLUSTER, its data and $STATE"
    kind delete cluster --name "$CLUSTER" --kubeconfig "$KUBECONFIG"
    local still_exposed=0
    cmd_unexpose || still_exposed=1
    rm -rf "${STATE:?}/secrets" "${STATE:?}/tls"
    rm -f "$STATE"/{host,node,values.yaml,package.json,key.new,kubeconfig}
    rmdir "$STATE" 2>/dev/null || true
    return "$still_exposed"
}

main() {
    local command="${1:-}"
    [ $# -eq 0 ] || shift
    case "$command" in
        up | upgrade | module | test | expose | unexpose | status | passwords | stop | start | down) "cmd_$command" "$@" ;;
        *) sed -n '3,24p' "$0"; exit 2 ;;
    esac
}

# On one line, so bash has read all it will run: `up` takes many minutes, and a shell reads on from
# where it was in a file that was edited meanwhile.
main "$@"; exit
