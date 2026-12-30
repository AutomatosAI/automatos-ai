# Runbook — Automatos Cluster Agent (Private k3s / EKS / GKE Bridge)

**Audience:** Platform engineers and cluster operators connecting private Kubernetes or k3s clusters (behind NAT, corporate firewalls, or private VPCs) to Automatos SaaS or Enterprise without opening inbound ports or sharing `kubeconfig` credentials.

**Related runbooks:**
- [Non-Techie PDLC Concierge & Automation Blueprints](./pdlc-non-techie-concierge.md)
- [Automatos CLI Reference](./automatos-cli.md)

---

## 1. Architecture Overview

The **Automatos Cluster Agent** (`charts/automatos-cluster-agent`) is an outbound-only deployment runner that operates entirely inside your private cluster:

```text
+-------------------------------------------------------+
|  Private Cluster (k3s / EKS / GKE, behind NAT/VPC)    |
|                                                       |
|  [automatos-agent pod]                                |
|    - Zero listening ports / Services / Ingresses      |
|    - Dedicated identity Secret:                       |
|      automatos-agent-identity (Ed25519 + X25519)      |
|    - Namespace-scoped Role/RoleBinding ONLY for       |
|      allowedNamespaces + managedSecretNames           |
|    - Optional isolated sandboxNamespace               |
|      (default-deny egress, zero app Secret access)    |
+--------------------------+----------------------------+
                           |
         Strictly OUTBOUND TLS 1.3 HTTPS
         Rotating poll credential + Ed25519 PoP signature
                           |
                           v
+-------------------------------------------------------+
|  Automatos Control Plane (SaaS / Enterprise)          |
|    - Zero inbound TCP to customer cluster             |
|    - Zero customer kubeconfig stored                  |
|    - Signs short-lived job envelopes (<= 5 min TTL)   |
|    - Encrypts secrets to agent X25519 public key      |
|    - Purges job ciphertext immediately on completion  |
+-------------------------------------------------------+
```

**Hard architectural boundaries:**
- **Zero inbound firewall holes:** The agent opens no listening ports, no Kubernetes `Service`, no `Ingress`, and no `NodePort`. Its default `NetworkPolicy` sets `ingress: []` (deny all ingress).
- **Zero `kubeconfig` in SaaS:** Cluster API credentials never leave the cluster; the agent uses its local Kubernetes `ServiceAccount` restricted strictly to declared namespaces.
- **Zero `ClusterRole` / `cluster-admin`:** The Helm chart renders strictly namespace-scoped `Role` and `RoleBinding` resources — never cluster-wide RBAC.

---

## 2. One-Command Helm Bootstrap

### Step 1 — Issue a single-use bootstrap token (15-minute TTL)
From a terminal authenticated with `automatos` CLI (or via **PDLC Studio → Clusters → Register Cluster**), generate a short-lived single-use bootstrap token declaring the exact namespaces and `automatos-managed` secret names the agent may touch:

```bash
automatos pdlc cluster bootstrap-token \
  --name "Production k3s East" \
  --cluster-slug prod-k3s-east \
  --namespace acme-dev \
  --namespace acme-stg \
  --namespace acme-prod \
  --managed-secret acme-factory-webhook-secret \
  --managed-secret acme-factory-env-config \
  --sandbox-namespace automatos-sandbox
```

The command returns:
- `cluster_id`
- `bootstrap_token` (single-use, expires in 15 minutes; never committed to Git)
- Ready-to-run `helm_install_command`

Generate a zero-plaintext `values.yaml` file locally (required for the install command below; safe for version control):

```bash
automatos pdlc cluster helm-values \
  --cluster-slug prod-k3s-east \
  --namespace acme-dev \
  --namespace acme-stg \
  --namespace acme-prod \
  --managed-secret acme-factory-webhook-secret \
  --managed-secret acme-factory-env-config \
  --sandbox-namespace automatos-sandbox \
  --control-plane-url https://app.automatos.ai \
  > cluster-agent-values.yaml
```

### Step 2 — Install the chart into your private cluster
By default (`createNamespaces: true`), the Helm chart creates `allowedNamespaces` and `sandboxNamespace` automatically. Install the OCI Helm chart passing the single-use token only at install time (or via a pre-created `existingBootstrapSecret`):

```bash
helm install automatos-agent oci://ghcr.io/automatosai/charts/automatos-cluster-agent \
  --namespace automatos-system \
  --create-namespace \
  -f cluster-agent-values.yaml \
  --set bootstrapToken="<SINGLE_USE_BOOTSTRAP_TOKEN>"
```

If your cluster policy requires pre-creating namespaces outside Helm, create each namespace individually and pass `--set createNamespaces=false`:

```bash
for ns in automatos-system acme-dev acme-stg acme-prod automatos-sandbox; do
  kubectl create namespace "$ns" --dry-run=client -o yaml | kubectl apply -f -
done
helm install automatos-agent oci://ghcr.io/automatosai/charts/automatos-cluster-agent \
  --namespace automatos-system \
  -f cluster-agent-values.yaml \
  --set createNamespaces=false \
  --set bootstrapToken="<SINGLE_USE_BOOTSTRAP_TOKEN>"
```

Wait for the agent pod to register and verify it appears `online`:

```bash
kubectl -n automatos-system rollout status deploy/automatos-agent-automatos-cluster-agent
automatos pdlc cluster list
```

### Flat `values.yaml` Configuration Reference

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `controlPlaneUrl` | `string` | `"https://app.automatos.ai"` | Automatos SaaS or Enterprise HTTPS base URL. Non-localhost `http://` is rejected unless `allowInsecureHttp: true` (dev only). |
| `clusterSlug` | `string` | `"my-private-cluster"` | Unique DNS-safe cluster identifier matching the registration slug (`a-z`, `0-9`, `-`). |
| `bootstrapToken` | `string` | `""` | Single-use 15-minute registration token (pass via `--set`, never commit to Git). Alternatively set `existingBootstrapSecret` holding key `bootstrapTokenSecretKey` (default `bootstrap_token`). |
| `allowedNamespaces` | `list[string]` | `[]` | Explicit allowlist of app namespaces (for example `["acme-dev", "acme-stg", "acme-prod"]`). Creates one namespace-scoped `Role` + `RoleBinding` per entry. |
| `managedSecretNames` | `list[string]` | `[]` | Explicit allowlist of `automatos-managed` Secret names the agent may `get`/`update`/`patch`. Wildcards (`*`, `?`), `automatos-agent-identity`, and `sh.helm.release.*` are forbidden. |
| `sandboxNamespace` | `string` | `""` | Optional isolated namespace (for example `"automatos-sandbox"`) for opt-in `ephemeral_sandbox_check` jobs. Must not overlap `allowedNamespaces`. |
| `createManagedSecretPlaceholders` | `bool` | `true` | Pre-creates empty `automatos-managed` placeholder Secrets (`data: {}`) in each allowed namespace so namespace-scoped `Role` rules with explicit `resourceNames` (zero wildcard `create`) can sync secrets immediately without `403`. |
| `rolloutTimeoutSeconds` | `int` | `180` | Max seconds to wait for Deployment readiness before triggering automatic rollback. |
| `pollIntervalSeconds` | `int` | `5` | Outbound polling interval against the control plane. |
| `replayCacheTtlSeconds` | `int` | `360` | Minimum in-agent seen-nonce replay cache TTL (`>= 360s`, exceeding the 300s max envelope TTL). |
| `controlPlanePublicKeyEd25519` | `string` | `""` | Optional pinned control-plane Ed25519 public key (base64 or PEM) for envelope signature verification. |
| `networkPolicy.enabled` | `bool` | `true` | Enforces default-deny ingress (`ingress: []`) and egress limited to kube-system DNS, `kubeApiPorts` (`443`, `6443`), and `controlPlanePort` (`443`). |

---

## 3. Security Model

### 3.1 Single-Use Bootstrap → Persistent In-Cluster Identity
1. The workspace admin generates a bootstrap token; only its SHA-256 hash (`bootstrap_token_hash`) and 15-minute expiry are stored in `pdlc_cluster_agents`.
2. On startup, the agent generates an **Ed25519** signing keypair and an **X25519** secret-encryption keypair locally inside the cluster and stores them in its dedicated namespace-scoped Secret **`automatos-agent-identity`** (in the agent's release namespace, protected by a dedicated `Role` allowing only `resourceNames: ["automatos-agent-identity"]`).
3. The agent calls `POST /api/v1/pdlc/clusters/register` over TLS 1.3 presenting the bootstrap token and its public keys.
4. The control plane marks `bootstrap_token_consumed_at` immediately (any second registration attempt fails closed) and returns a scoped cluster ID, `key_id` (`kid`), and short-lived **rotating poll credential**.

### 3.2 Rotating Poll Credential + Ed25519 Proof-of-Possession (PoP)
Every subsequent `POST /api/v1/pdlc/clusters/{id}/poll` and `POST /api/v1/pdlc/clusters/{id}/jobs/{job_id}/report` request MUST carry BOTH:
- The active rotating poll credential (`poll_credential_hash`, rotated automatically before expiry), AND
- An **Ed25519 Proof-of-Possession signature** computed over:

```text
<HTTP_METHOD>\n<REQUEST_PATH>\n<X-Automatos-Timestamp>\n<SHA256_HEX(RAW_BODY)>
```

Requests with missing/invalid signatures, expired credentials, or timestamps outside ±60 seconds are rejected immediately.

### 3.3 Signed Job Envelopes & Seen-Nonce Replay Cache
Every dispatched job (`deploy`, `sync_secret`, `rollback`, `ephemeral_sandbox_check`) arrives as a signed `cluster_job_envelope@1` carrying `kid`, unique `nonce`, `issued_at`, and `expires_at` (`<= 300s` TTL). Before executing any job, the agent verifies:
1. Envelope signature matches the active control-plane key for `kid` and has not expired.
2. `nonce` has not been seen in the agent's **per-process in-memory seen-nonce replay cache** (`replayCacheTtlSeconds >= 360s`, strictly covering the 300s max envelope TTL so retried envelopes within the same process cannot replay; across pod restarts the in-memory cache resets, with exposure bounded by the short 300s envelope expiry and single-lease control-plane dispatch).
3. `target_namespace` is strictly inside `allowedNamespaces` (or equals `sandboxNamespace` for `ephemeral_sandbox_check`).
4. Container images are pinned by immutable `@sha256:` digest matching the attested digest and preserve hardened pod security (`runAsNonRoot: true`, `allowPrivilegeEscalation: false`, `capabilities.drop: ["ALL"]`, `readOnlyRootFilesystem: true`).

### 3.4 `X25519` + HKDF-SHA256 + AES-256-GCM Secret Sync, Memory Zeroing & Ciphertext Purge
For `sync_secret` jobs (such as per-environment HMAC webhook secrets and staging allowlists):
1. The control plane seals the secret payload to the agent's active `kid`-tagged **`X25519`** public key using ephemeral ECDH + **HKDF-SHA256** + **AES-256-GCM**.
2. The agent verifies the envelope signature, nonce, `kid`, target namespace, and that the target Secret name is explicitly listed in `managedSecretNames`.
3. The agent decrypts into mutable `bytearray` buffers in memory, patches the target `automatos-managed` Secret, and **immediately zeros every decrypted buffer in memory** (`zero_bytearray`).
4. As soon as the job reaches `completed_at` or `expired`, the control plane **purges `pdlc_cluster_jobs.signed_envelope` ciphertext** from PostgreSQL, replacing it with a non-sensitive audit stub (`{purged: true, job_type, kid, digest}`).

### 3.5 Least-Privilege Namespace RBAC (Zero `ClusterRole`)
- **App namespaces (`allowedNamespaces`):** Each namespace receives a `Role` + `RoleBinding` granting only:
  - `apps/deployments`, `apps/replicasets`: `get, list, watch, create, update, patch`
  - `pods`, `events`: `get, list, watch`
  - `configmaps`, `networking.k8s.io/networkpolicies`: `get, list, create, update, patch`
  - `secrets`: `get, update, patch` **strictly scoped to `resourceNames: managedSecretNames`** (never wildcard `*`, never `create` on arbitrary secrets, never `automatos-agent-identity`, and never `sh.helm.release.v1.*`).
- **Agent runtime hardening:** Pod runs as non-root (`uid/gid 10001`), `readOnlyRootFilesystem: true`, `allowPrivilegeEscalation: false`, `capabilities.drop: ["ALL"]`, and `seccompProfile.type: RuntimeDefault`.

### 3.6 Isolated `automatos-sandbox` Namespace (`ephemeral_sandbox_check`)
When `sandboxNamespace` (for example `automatos-sandbox`) is configured:
- The Helm chart enforces that `sandboxNamespace` does **not** overlap `allowedNamespaces`.
- The agent receives a separate `Role` + `RoleBinding` inside `automatos-sandbox` scoped strictly to `batch/jobs` (`get, list, watch, create, delete`) and `pods` / `pods/log` (`get, list, watch`) — **zero Secret permissions**.
- A dedicated **`NetworkPolicy` (`*-sandbox-deny-all`)** sets `ingress: []` and `egress: []` (default-deny all traffic) for every pod in `automatos-sandbox`.
- Sandbox test pods (`app.check` / `pytest`) have **zero RBAC or volume access to `dev`, `stg`, or `prod` Secrets**.

---

## 4. Day-2 Operations

### 4.1 Zero-Downtime Key Rotation
Rotate the agent's Ed25519 signing and `X25519` secret-encryption keypairs without interrupting queued jobs:

```bash
# Request rotation from the control plane (or click Rotate Keys in PDLC Studio -> Clusters)
automatos pdlc cluster rotate-keys <cluster_id>
```

How zero-downtime rotation works:
1. The control plane records a rotation request (or accepts new PoP-signed public keys directly from the agent via `POST /api/v1/pdlc/clusters/{id}/rotate-keys`).
2. The agent generates a fresh Ed25519 + `X25519` bundle, updates `automatos-agent-identity`, and registers the new public keys receiving a new `kid`.
3. Every signed envelope and sealed secret carries its `kid`, allowing in-flight jobs to complete cleanly while newly minted jobs immediately use the rotated keypair.
4. Verify the updated `KEY_ID` with `automatos pdlc cluster list`.

### 4.2 Rollout Monitoring & Automatic Rollback
- Inspect recent jobs and confirm `PURGED=true` on completed secret-sync envelopes:

```bash
automatos pdlc cluster jobs <cluster_id>
```

- Follow live rollout conditions on the unified Change Timeline:

```bash
automatos pdlc timeline <run_id>
```

- **Automatic rollback:** During every `deploy` job, the agent watches the target Deployment's readiness conditions for up to `rolloutTimeoutSeconds` (default `180s`). If pods crash-loop, fail readiness probes, or fail to converge within the timeout:
  1. The agent automatically rolls the Deployment back to the previous `ReplicaSet` revision (by revision number).
  2. The agent reports `status: rolled_back` with diagnostic pod/event summaries over PoP-signed `/report`.
  3. `change_timeline@1` updates to `rolled_back` and records a signed audit event so operators see the exact cause without SSHing into the cluster.
  4. **Rollback limits & manual recovery:** On a failed **first** deployment (no earlier `ReplicaSet` exists) or if the previous `ReplicaSet` is itself unhealthy, the Deployment may remain degraded even after reporting `rolled_back`. Inspect `kubectl -n <ns> rollout history deploy/<app>` and `kubectl -n <ns> describe pods` and either deploy a fixed attested digest or run `kubectl -n <ns> rollout undo deploy/<app> --to-revision=<known-good-rev>`.

### 4.3 Immediate Revocation & Decommissioning
If a cluster is decommissioned or an agent pod is suspected compromised, revoke it immediately:

```bash
# 1. Immediately invalidate poll credentials and reject all future /poll & /report calls
automatos pdlc cluster revoke <cluster_id>

# 2. Confirm status is "revoked"
automatos pdlc cluster list

# 3. Remove the agent workload, RBAC, and identity secret from the cluster
helm uninstall automatos-agent --namespace automatos-system
kubectl -n automatos-system delete secret automatos-agent-identity --ignore-not-found
```

Revocation takes effect immediately on the control plane: any subsequent poll or report from the revoked agent is rejected with `401`/`403`, and no new deploy or `sync_secret` jobs can be queued for that cluster.

---

## 5. Quick Troubleshooting

| Symptom | Likely Cause | Action |
| --- | --- | --- |
| Agent stays `pending_registration` | Bootstrap token expired (>15 min) or already consumed | Issue a fresh token with `automatos pdlc cluster bootstrap-token` and upgrade the release with `--set bootstrapToken=<NEW_TOKEN>`. |
| `401` on `/poll` or `/report` | Node clock drift exceeding ±60s or revoked cluster | Verify NTP sync on cluster nodes; check `automatos pdlc cluster list` to confirm status is not `revoked`. |
| `403 Forbidden` on first `sync_secret` | `createManagedSecretPlaceholders: false` and Secret does not exist yet, or Secret name missing from `managedSecretNames` | Keep `createManagedSecretPlaceholders: true` (default) and verify the exact Secret name is listed in both `managedSecretNames` and cluster registration. |
| Job rejected with namespace/digest error | Promotion targeted a namespace not in `allowedNamespaces` or image lacked an immutable `@sha256:` digest | Add the namespace to `allowedNamespaces` via Helm upgrade and re-register/update cluster allowlist; confirm CI emits GHCR `@sha256:` digests. |
| Sandbox check fails to start | `sandboxNamespace` not created or overlaps `allowedNamespaces` | Create a dedicated namespace (for example `automatos-sandbox`) disjoint from `allowedNamespaces` and pass `--sandbox-namespace automatos-sandbox`. |
