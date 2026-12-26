# Automatos AI Helm chart

Installs Automatos AI on Kubernetes: the API, a database migration Job, the web
app, the workspace worker and, with `qdrant.enabled`, the memory store (Qdrant).
PostgreSQL (with the `pgvector` extension) and Redis are **external**: use managed
services, or anything you run yourself.

> **Two editions.** The default, `local`, is one workspace, one operator and **no
> login**: anyone who can reach the web app is the admin, so put it behind a VPN or
> an authenticating ingress. Its web app has its API address fixed at build time
> (`http://localhost:8000`), so you reach it with `kubectl port-forward` (below).
> `enterprise` signs people in with your organisation's identity provider and needs
> the ingress, so that the web app and the API answer on one host: see
> [The enterprise edition](#the-enterprise-edition).

## What it deploys

| Resource | What it does |
|---|---|
| Job `<release>-migrate` | A `pre-install`/`pre-upgrade` hook running `docker-entrypoint.sh migrate`: waits for PostgreSQL, builds an empty database, migrates, seeds, and (local edition) creates the workspace and operator. A failure fails the install or upgrade. |
| Deployment `<release>-api` | The API. It starts uvicorn with `AUTOMATOS_SKIP_MIGRATIONS=true`, so the image's entrypoint runs no boot step and the Job is the only thing that changes the schema. One replica by default; see "More than one API replica" below. |
| Deployment `<release>-frontend` | The web app: the edition's own image, `frontend.image` (local) or `frontend.enterpriseImage` (enterprise), as `edition.authEdition` names. |
| Deployment `<release>-worker` | The workspace worker (Code Canvas runtime). One pod, `Recreate` strategy. It runs as uid 1000 with no capability, and nothing in the container can gain privileges (`allowPrivilegeEscalation: false`). It re-owns nothing: the storage must hand its volume over writable by the pod's group (`fsGroup: 1000`), and it stops with a message that says so when it cannot write the volume. |
| StatefulSet and Service `<release>-qdrant` (off by default) | The memory store: one Qdrant, with a disk of its own, reached by the API on port 6333. See [The memory store](#the-memory-store). |
| NetworkPolicy `<fullname>-qdrant` (with `qdrant.enabled`, unless `qdrant.networkPolicy.enabled=false`) | Ingress-only policy selecting the memory store and allowing TCP 6333 strictly from this release's API pods; TCP 6334 and all other ports are denied from all pods (including API pods), and all other pods (in-namespace and cross-namespace) are denied. See [The memory store](#the-memory-store). |
| Deployment and Service `<release>-sandbox-runner` (off by default, and to stay off for now) | The worker's optional command isolation. It cannot run commands on Kubernetes yet. See [Command isolation (sandbox runner)](#command-isolation-sandbox-runner). |
| ServiceAccounts `<fullname>-api`, `<fullname>-frontend`, `<fullname>-worker`, `<fullname>-migrate`, and `<fullname>-qdrant` with the memory store | One account for each component, so a cloud role you tie to one reaches that component only (`<fullname>` is the prefix the chart puts on every resource's name: the release name, with `-automatos` added unless the release name already contains it (release `demo`: `demo-automatos`)). The migration Job's account is a hook that runs just before the Job. Helm deletes it once the hooks succeed; after a failed Job it can be left behind until the next install or upgrade replaces it. None of them mounts a token for the cluster's own API: nothing in Automatos calls it. |
| PVC `<release>-workspaces` | Agent files: the worker reads and writes, the API reads. Kept on `helm uninstall`. Pods on several nodes need `ReadWriteMany` storage. Not created when either side names a claim of its own (`workspaces.api.existingClaim`, `workspaces.worker.existingClaim`). |
| PVC `<release>-api-data` | The API's files at `/app/data`: uploads, brand files and generated documents. Kept on `helm uninstall`. With `ReadWriteOnce`, the default, every rollout stops the old API pod first, so the API is down until the new pod is ready. |
| Ingress (off by default) | `/api`, `/ws` and exactly `/.well-known/automatos.json` (the discovery document a phone reads) to the API, everything else to the web app, its own `/.well-known/` files among it. `/exports/`, `/health`, `/metrics` and `/docs` are not routed. The enterprise edition needs it; the local web app calls `http://localhost:8000`, fixed at build time. |

## Install

1. Create the Secret. The chart never generates or stores secrets:

   ```bash
   kubectl create namespace automatos
   kubectl -n automatos create secret generic automatos-secrets \
     --from-literal=DATABASE_URL='postgresql://USER:PASSWORD@HOST:5432/DB' \
     --from-literal=REDIS_URL='redis://:PASSWORD@HOST:6379/0' \
     --from-literal=API_KEY="$(openssl rand -hex 24)" \
     --from-literal=CREDENTIAL_ENCRYPTION_KEY="$(python3 -c 'import base64, os; print(base64.urlsafe_b64encode(os.urandom(32)).decode())')" \
     --from-literal=WORKER_INTERNAL_TOKEN="$(openssl rand -hex 24)"
   ```

   | Key | |
   |---|---|
   | `DATABASE_URL` | PostgreSQL with `pgvector`. |
   | `REDIS_URL` | `redis://` is a plain connection. A Redis that requires TLS takes `rediss://`, and the server's certificate and host name are then checked against the image's trust store; nothing in the address can switch that check off. A user name (a Redis ACL user) goes before the password: `rediss://USER:PASSWORD@HOST:6379/0`. |
   | `API_KEY` | The platform API key. |
   | `CREDENTIAL_ENCRYPTION_KEY` | A Fernet key. **Keep it and back it up**: credentials saved in the app are encrypted with it, and every pod must share it. |
   | `AUDIT_SIGNING_KEY` | Recommended. At least 32 random characters (`openssl rand -hex 32`), the same for every pod. Signs each row of the audit log, so that a changed one is caught. **Keep a copy outside the database**: without it, the rows it signed cannot be checked. Without it from the start, rows are kept and not signed. |
   | `AUDIT_SIGNING_KEYS_PREVIOUS` | Optional. The keys before it, separated by commas: they check older rows and sign nothing. |
   | `COMPOSIO_API_KEY` | Optional. Connected apps, through Composio. The enterprise edition also needs `ENTERPRISE_CALLS_COMPOSIO: "true"` in `config`. |
   | `WORKER_INTERNAL_TOKEN` | Required while `worker.enabled` is true. Shared secret between the API and the worker (must hold the same value in `worker.existingSecret` when the worker uses its own Secret). |
   | `ANTHROPIC_API_KEY`, `CLAUDE_CODE_OAUTH_TOKEN` | Optional. For the worker's Code Canvas agent. |
   | `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` | Optional. Object storage credentials, for S3 or for MinIO with `S3_ENDPOINT_URL` in `config`. |
   | `OIDC_CLIENT_SECRET` | The enterprise edition only, and required there: the application's client secret at your identity provider. |
   | `QDRANT_API_KEY` | Required while `qdrant.enabled` is true, and not empty; not read otherwise. The memory store requires it on every request but its health checks, and the API sends it. |
   | `OWN_MODEL_API_KEY` | Optional, in every edition, locked or not. The key of your own model server, sent to its address only (`edition.enterprise.models.ownServer.address`, or `OWN_MODEL_BASE_URL` in `config`). A server that takes no key needs none. |
   | `OWN_MODEL_EMBEDDING_API_KEY` | Optional. The key of an embedding server at an address other than the chat address. |

2. Install:

   ```bash
   helm install automatos charts/automatos -n automatos \
     --set existingSecret=automatos-secrets --wait --timeout 20m
   ```

3. Reach it (see the note at the top):

   ```bash
   kubectl -n automatos port-forward svc/automatos-api 8000:8000 &
   kubectl -n automatos port-forward svc/automatos-frontend 3000:3000 &
   open http://localhost:3000
   ```

LLM keys are added in the app (Settings → Models) and stored encrypted in the
database.

## Install a released version

Each release (a `vMAJOR.MINOR.PATCH` tag) publishes this chart to GHCR as an OCI
artifact, with its `version` and `appVersion` set to the release's version and every
image named by the digest that release published and signed, the web image of each
published edition included (`frontend.image` for local, `frontend.enterpriseImage` for
enterprise). No checkout is needed:

```bash
helm install automatos oci://ghcr.io/automatosai/charts/automatos --version 0.7.0 \
  -n automatos --set existingSecret=automatos-secrets --wait --timeout 20m
```

A version is released when its release run (the `images` workflow on the tag) has
finished green. Check the chart's and the images' signatures with the command in
[`docs/deployment-infrastructure/releases.md`](../../docs/deployment-infrastructure/releases.md#checking-a-signature)
before you trust them. Name the version: a release never replaces a published
version, so the same version always installs the same images. The registry does not
enforce that; the release workflow's checks and the repository's tag ruleset do. The
same page covers release candidates and what a run that fails part-way leaves behind.

## Supported Kubernetes versions

CI renders the chart and checks it against the schemas of Kubernetes **1.31** (the
oldest it supports) and **1.37** (the newest), on every change to the chart
(`.github/workflows/chart.yml`).

## Settings

See [`values.yaml`](values.yaml). The ones you're most likely to change:

| Value | Default | |
|---|---|---|
| `existingSecret` | *(required)* | The Secret above. |
| `edition.authEdition` | `local` | Which edition the API and the web app run: `local`, `enterprise` (below) or `saas` (the hosted edition), spelled exactly so. Rendering stops on any other spelling. |
| `edition.defaultWorkspaceId` | `00000000-…-0000000000c1` | The local workspace's id; in enterprise, the default workspace's (a UUID). |
| `edition.enterprise.*` | empty | The enterprise edition's sign-in: [The enterprise edition](#the-enterprise-edition). |
| `config` | optional services off | Extra non-secret settings for the API and the Job: a name `orchestrator/config.py` reads, e.g. `S3_ENDPOINT_URL`, `QDRANT_URL`. Rendering fails on `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` (they go in the Secret), on `DOCUMENT_UPLOAD_DIR` and `DOCUMENT_STORAGE_DIR` while `api.data` is on (and, while it is off under a read-only root, on either outside the API's scratch volumes), on `HOME` under the API's read-only root (the chart sets it), on `DATABASE_SSLMODE` and `DATABASE_SSLROOTCERT` (set `database.*`), on `OIDC_CLIENT_SECRET`, `OWN_MODEL_API_KEY`, `OWN_MODEL_EMBEDDING_API_KEY`, `AUDIT_SIGNING_KEY` and `AUDIT_SIGNING_KEYS_PREVIOUS` (they go in the Secret), with `qdrant.enabled` on a non-empty `QDRANT_URL` (the chart sets it) and on `QDRANT_API_KEY` (it goes in the Secret), and in the enterprise edition on each setting `edition.enterprise` sets and on `SESSION_COOKIE_NAME` and `SESSION_CSRF_HEADER`. Quote `LOCAL_REMOTE_ACCESS`: YAML reads a bare `off` as `false`, which the API refuses. |
| `config.LOG_FORMAT`, `config.LOG_LEVEL` | unset (text), `INFO` | The logs (PRD-282). `LOG_FORMAT: json` writes one JSON record per line from the API and the worker, each with its own service name; unset, every pod writes text as before. The migration Job is given both, but its output (the start script's lines, the migration tool's and the seed loader's) stays text at its own level. `LOG_LEVEL` is the API's level: `DEBUG`, `INFO`, `WARNING`, `ERROR` or `CRITICAL` (`WARN` and `FATAL` too), in any case; `DEBUG` is for a development install. The worker is not given it and keeps its image's `INFO`. Rendering stops on a `LOG_FORMAT` other than `text` or `json` and on a `LOG_LEVEL` the code does not read; at run time either would be the default, with one warning. |
| `config.MODULES_ALLOWED` | unset | PRD-290: the ids of modules (`<namespace>.<slug>`, comma-separated) the install allows although they have a service or built-in part, such as a program of your own. Unset, only modules made of data parts are allowed. A registered provider and a hosted plan's list still answer first. An entry that is not a module id is ignored, with a warning in the API's log. |
| `database.sslmode`, `database.caConfigMap`, `database.caKey` | empty, empty, `ca.crt` | TLS on every connection to PostgreSQL, from the API, the migration Job and the worker. `sslmode` sets `DATABASE_SSLMODE`; `verify-full` checks the server's certificate and its host name. `caConfigMap` names a ConfigMap you create in the release's namespace holding the CA that signed the server's certificate (for a managed database, the provider's bundle), under the key `caKey`, as a PEM file (the three read a file: libpq's `system` store is not used): the chart mounts it read-only at `/etc/automatos/database-ca` in all three and sets `DATABASE_SSLROOTCERT` to the file. It needs `sslmode` `verify-ca` or `verify-full`, and each of those needs it: rendering stops on one without the other. In the enterprise edition rendering stops unless `sslmode` is `verify-full` with `caConfigMap` (PRD-278 D-6), and its API refuses to start without `DATABASE_SSLMODE=verify-full`. The API enforces that rule itself; the worker and the migration step get it only from these values, so an enterprise install made without this chart must set `DATABASE_SSLMODE=verify-full` and `DATABASE_SSLROOTCERT` on all three. When you change the ConfigMap, the kubelet updates the mounted file after its sync delay (a minute or so); each new connection then trusts the new file, while a connection already open keeps its session until it closes, and a file with no certificate in it stops a pod at its next start. Keep the old and the new CA in one bundle until the server presents its new certificate, and restart the pods to be certain. All empty: nothing is set or mounted, and each connection behaves as before. Example: `kubectl -n automatos create configmap database-ca --from-file=ca.crt=<bundle>.pem`, then `--set database.sslmode=verify-full --set database.caConfigMap=database-ca`. The API holds two session-level advisory locks on this database, the scheduler's lock and the start-up lock its boot seeding takes, so a connection pooler in transaction mode, which hands each transaction a different server connection, cannot sit between the API and PostgreSQL: connect it directly, or through a pooler in session mode. |
| `api.image.tag`, `frontend.image.tag`, `frontend.enterpriseImage.tag`, `worker.image.tag` | the chart's `appVersion` (`edge`) | Pin a `sha-…` or version tag for repeatable installs (below). |
| `api.image.digest`, `frontend.image.digest`, `frontend.enterpriseImage.digest`, `worker.image.digest` | empty | `sha256:<64 hex>`: the pod runs `repository@digest`, that exact build, whatever the tag. |
| `api.image.pullPolicy`, `frontend.image.pullPolicy`, `frontend.enterpriseImage.pullPolicy`, `worker.image.pullPolicy` | empty: the chart chooses | `Always` for a tag that moves (`edge`, or a `MAJOR.MINOR` release line), `IfNotPresent` for a digest or a fixed tag. A value you set is used as given. |
| `frontend.enterpriseImage.repository` | `ghcr.io/automatosai/automatos-enterprise-frontend` | The enterprise edition's web image, which the chart runs in place of `frontend.image` when `edition.authEdition` is `enterprise`. Each web image is built for one edition. |
| `frontend.mediaOrigins` | empty | Enterprise only: the origins the browser may load media from (your object storage's public host), which the web server adds to its content security policy when it starts (`MEDIA_ORIGINS`). Up to 16, separated by commas or spaces, each `https://<host>[:port]` or `https://*.<domain>.<suffix>[:port]`. Name the narrowest host that works, your storage's own public host, rather than a wildcard. Rendering fails on a value the server would refuse, and on any value in another edition. |
| `workspaces.storageClass`, `workspaces.accessModes` | cluster default, `ReadWriteMany` | |
| `workspaces.api.existingClaim`, `workspaces.worker.existingClaim` | empty | A claim that already exists for that side of the agent-files volume; the chart then creates none. In one namespace, a claim named for either side serves both. With `worker.namespace`, both are required (below). |
| `worker.namespace` | empty: the release's namespace | The worker's Deployment, Service and account go there, and the API's `WORKER_INTERNAL_URL` becomes `http://<fullname>-worker.<namespace>.svc:8081`. The release's own namespace counts as empty. See "The worker in a namespace of its own" below. |
| `worker.existingSecret` | empty: `existingSecret` | The worker's own Secret, in the worker's namespace. The worker reads no other: `DATABASE_URL`, `REDIS_URL` and `WORKER_INTERNAL_TOKEN` (required — the same value as in `existingSecret`), `ANTHROPIC_API_KEY`, `CLAUDE_CODE_OAUTH_TOKEN` and `OTEL_EXPORTER_OTLP_HEADERS` (optional). |
| `api.data.enabled`, `api.data.size`, `api.data.storageClass`, `api.data.accessModes` | on, `10Gi`, cluster default, `ReadWriteOnce` | The API's files. Off, they're lost on every restart. `accessModes` can't change once the claim exists; more than one API replica needs a mode other than `ReadWriteOnce` or `ReadWriteOncePod`. The storage must honour the pod's `fsGroup`, or the API can't write here: some NFS-style drivers don't. |
| `serviceAccount.create` | `true` | The chart creates one account for each component (above). `false`: it creates none, and each pod runs under the account `serviceAccount.<component>.name` names, or the namespace's `default`; several components may name the same one. |
| `serviceAccount.api`, `.frontend`, `.worker`, `.migrate`, `.qdrant` (`.name`, `.annotations`) | `<fullname>-<component>`, none | `name` renames that account; `annotations` go on it alone, e.g. `eks.amazonaws.com/role-arn` or `iam.gke.io/gcp-service-account` on the API's. With `serviceAccount.create=true` each account needs a name of its own. Tying a role to an account is yours to do; a token a cloud's webhook projects for that role (EKS IRSA) is separate from the cluster token the chart turns off. |
| `api.readOnlyRootFilesystem`, `frontend.readOnlyRootFilesystem`, `worker.readOnlyRootFilesystem`, `migrations.readOnlyRootFilesystem` | `true` | A read-only root file system for that component's container, with an `emptyDir` at each path it writes outside its volumes (below). `false`: the root stays writable and nothing is mounted for it, as before chart 0.9.0. |
| `api`, `frontend`, `worker`, `migrations`, `qdrant` (`.nodeSelector`, `.tolerations`, `.affinity`, `.topologySpreadConstraints`) | empty: anywhere | Where that component's pods may run, each rendered as given into its pod spec. For the worker on nodes of its own: `worker.nodeSelector` for their label and `worker.tolerations` for their taint. |
| `qdrant.enabled` | off | The memory store, below. Off: nothing is rendered, and the API uses `config.QDRANT_URL` as before. |
| `qdrant.image.repository`, `qdrant.image.digest`, `qdrant.image.pullPolicy` | `docker.io/qdrant/qdrant`, the digest `docker-compose.yml` pins, empty | The store's image, always by digest: rendering stops without one. A test holds the digest equal to the compose file's. |
| `qdrant.storage.size`, `.storageClass`, `.accessModes` | `10Gi`, cluster default, `ReadWriteOnce` | The store's disk. None can change once the claim exists. The storage must honour the pod's `fsGroup` (1000). |
| `qdrant.snapshots.sizeLimit` | unset: no limit | A size limit on the scratch volume snapshots are made in, e.g. `20Gi`. A snapshot can be as large as the data, and a pod over the limit is evicted. |
| `qdrant.resources` | 100m CPU and 512Mi requested, 2Gi limit | Qdrant keeps vectors in memory by default: size the limit to the memories you keep. |
| `qdrant.networkPolicy.enabled` | `true` | Renders an ingress-only `NetworkPolicy` for Qdrant when `qdrant.enabled` is true, allowing TCP 6333 strictly from this release's API pods. TCP 6334 and all ports other than TCP 6333 are denied from all pods (including API pods), and all other pods (in-namespace and cross-namespace) are denied. Set `false` to opt out. |
| `ingress.*` | off | |
| `otel.enabled`, `otel.endpoint` | off | OpenTelemetry traces from the API, the worker and the web app's server side, and the API's GenAI metrics, over OTLP/HTTP to your collector ([`deploy/otel/`](../../deploy/otel/) has a reference config). Headers for the endpoint go in the Secret as `OTEL_EXPORTER_OTLP_HEADERS`. `otel.samplerRatio` keeps a share of new traces; `otel.resourceAttributes` adds to the pod and namespace names on every span. |
| `sessionMode.enabled` | off | Session mode: your own Claude Code, Codex or Copilot sessions as agents, through the CLI host on your machine. Local edition only. Each session's files are uploaded into the workspace volume; the projects folder isn't browsable on a cluster. With the ingress on, `/api/v1/cli-hosts` gets its own Ingress (`sessionMode.ingressAnnotations`, a 64 MB body limit for ingress-nginx). |

## Pod security

Every container runs with the runtime's default system-call filter (`seccompProfile: RuntimeDefault`), cannot gain privileges (`allowPrivilegeEscalation: false`), drops every capability and adds none, and runs as a user other than root: the API, the migration Job, the worker and the memory store as uid 1000, the web app as uid 1001. Every pod passes the "restricted" pod security level.

The API's data volume and the workspaces volume must be storage that honours the pod's `fsGroup` (1000), so uid 1000 can write them; some NFS-style drivers do not. A worker that cannot write its volume stops at start, and its log says what the storage must provide. The worker's pod sets `fsGroupChangePolicy: OnRootMismatch`: the kubelet changes the volume's group and permissions only when its top folder does not already match, so a restart does not walk every agent file on a large volume.

Every container's root file system is read-only, so what runs stays what was released. Each component writes only to its volumes and to the scratch volumes below: `emptyDir`s, on the node's disk, emptied when the pod is replaced. [`docs/PRDS/PRD-280-US-103-WRITE-PATHS.md`](../../docs/PRDS/PRD-280-US-103-WRITE-PATHS.md) lists what writes each path, file and line.

| Component | Read-only root | Scratch volumes |
|---|---|---|
| API | yes | `/tmp`, `/home/automatos` (its `HOME`, which the chart sets), `/app/logs`; with `api.data.enabled=false`, `/app/documents` too |
| Migration Job | yes | `/tmp` |
| Web app | yes | none: its server writes no file |
| Worker | yes | `/tmp`, `/home/worker` (its `HOME`) |
| Memory store | yes, always | `/qdrant/snapshots`, `/qdrant/init`; its data is on its disk at `/qdrant/storage` |

Each component's `readOnlyRootFilesystem` value turns it off for that component alone; the memory store has none. A path of your own in `config` (a temporary folder, a log file) has to be under one of these, or the API cannot write it.

CI installs the chart into a kind cluster on every change to the chart (Markdown aside) or to an image's start-up (`.github/workflows/chart.yml`, `deploy/kind/strict.sh`), with the values in `deploy/kind/strict-values.yaml`, whose header lists what they turn on and what they do not exercise. The worker runs there in a namespace of its own, with a Secret of its own and the agent-files volume as two claims on one folder, as "The worker in a namespace of its own" below describes; the release's namespace and the worker's both enforce "restricted", and every pod must become ready. The worker must run as uid 1000 and write its volume, and the API must read what it wrote through its own claim. Every pod the release makes, the migration Job's included, must also be admitted by a second namespace that enforces "restricted", as a dry run, so a refusal names the pod and its violations. Every container and init container of those pods must set `readOnlyRootFilesystem: true` in its spec, and in the API, the web app and the worker, which keep running, a write to the root must fail. The memory store runs there too: it must run as uid 1000 with its root mounted read-only, answer the API's request with the API's key and refuse the same request without it, and, through the API's pod and with the key, create a collection, add a point, take a snapshot, list it, and delete the snapshot and the collection. Then the API runs as two replicas ("More than one API replica" below).

## The enterprise edition

`edition.authEdition=enterprise` signs people in with your organisation's identity
provider over OpenID Connect (PRD-277). The chart then runs the enterprise web image
(`frontend.enterpriseImage`) and gives the API and the migration Job the settings below.
Rendering fails, naming the value and never what it holds, when a required one is missing
or is one the API would refuse at start.

| Value | API setting | |
|---|---|---|
| `edition.enterprise.publicUrl` | `FRONTEND_URL` | Required. The install's public address, `https://<host>`, shared by the web app and the API. The sign-in callback and the session cookie are on its origin. |
| `edition.enterprise.clientIpHeader` | `CLIENT_IP_HEADER` | Required. The header your ingress controller sets to the caller's address (`X-Real-IP` for ingress-nginx). Sign-in limits requests by it and the audit log records it. Name the header your proxy sets on every request, overwriting any value the caller sent, or the header your proxies append to, with `clientIpProxyCount`. It must hold one IP address or IP addresses separated by commas; rendering stops on `Forwarded`, whose values are `for=` parameters. |
| `edition.enterprise.clientIpProxyCount` | `CLIENT_IP_PROXY_COUNT` | How many of your own proxies append the caller's address to `clientIpHeader`: a plain whole number, 1 to 8. 1 for one load balancer, 2 for a content network in front of one. Count every proxy of yours that appends to the header, an ingress controller set to append among them. The API reads the value that many from the header's end. Required when `clientIpHeader` is `X-Forwarded-For` or `X-Original-Forwarded-For`; if your proxies append to any other header, state the count for it too. Empty: the address is the first value of the header's last line. Rendering stops on `0`, on anything outside 1 to 8 and on quoted text that is not a plain whole number (`"01"`, `"1.0"`). Write it unquoted without a leading zero: YAML reads `010` as 8 and `1.0` as 1, and the chart cannot tell them from 8 and 1. |
| `edition.enterprise.oidc.issuer` | `OIDC_ISSUER` | Required. The provider's issuer address, `https` only. |
| `edition.enterprise.oidc.clientId` | `OIDC_CLIENT_ID` | Required. The application's client id at the provider. |
| `edition.enterprise.oidc.displayName` | `OIDC_DISPLAY_NAME` | The sign-in button's text, 1 to 64 characters, no `<` or `>`. Empty: "your organisation". |
| `edition.enterprise.oidc.scopes` | `OIDC_SCOPES` | Separated by spaces, `openid` among them. Empty: `openid profile email`. |
| `edition.enterprise.oidc.requiredClaims` | `OIDC_REQUIRED_CLAIMS` | The access rule: `claim=value` rules separated by `;`. The API requires one for an issuer many organisations share, and checks the rules' syntax at start. At a shared issuer the rule must name your organisation (`hd=<domain>` for Google, `tid=<tenant-id>` for Microsoft); start-up cannot check that. |
| `edition.enterprise.oidc.endpointHosts` | `OIDC_ENDPOINT_HOSTS` | Host names, besides the issuer's, where the provider's metadata may put its token endpoint and keys. They must resolve to public addresses: only the issuer's own host may resolve to a private one. |
| `edition.enterprise.oidc.caConfigMap`, `caKey` | `OIDC_CA_BUNDLE_FILE` | A ConfigMap you create in the release's namespace holding the CA of a provider with a private certificate, under `caKey` (`ca.crt`). Mounted read-only at `/etc/automatos/oidc-ca` in the API and the Job. |
| `edition.enterprise.defaultRole` | `ENTERPRISE_DEFAULT_ROLE` | `none` (the default), `viewer`, `editor` or `admin`: the role in the default workspace for anyone the access rule lets in. Any role but `none` needs `requiredClaims`. |
| `edition.enterprise.bootstrapAdmins` | `ENTERPRISE_BOOTSTRAP_ADMINS` | `sub:<subject>` and `email:<address>` entries, separated by commas: install admins at their first sign-in. The API checks the entries at start. |
| `edition.defaultWorkspaceId` | `DEFAULT_WORKSPACE_ID` | The default workspace the Job makes, with no owner, that sign-ins are recorded in. |
| `edition.enterprise.hostedServices.themeRevocations` | `ENTERPRISE_CALLS_THEME_REVOCATIONS` | `false` (the default) or `true`: pull Automatos's theme revocation list from `THEME_REVOCATIONS_URL` (PRD-277 US-704). |
| `edition.enterprise.hostedServices.cloudSync` | `ENTERPRISE_CALLS_CLOUD_SYNC` | `false` (the default) or `true`: Sync with Automatos Cloud, its catalogue and the themes it lists, from `AUTOMATOS_CLOUD_URL`. Needs `themeRevocations`. |
| `edition.enterprise.hostedServices.cloudItems` | `ENTERPRISE_CALLS_CLOUD_ITEMS` | `false` (the default) or `true`: the agents, Playbooks, packages and plugins a Sync brings from Automatos Cloud. Needs `cloudSync`. |
| `edition.enterprise.devicePairing` | `ENTERPRISE_DEVICE_PAIRING` | `false` (the default) or `true`: whether people may pair their phones (PRD-277 US-601). When enabled, each person pairs their own phone from Settings, signed in as themselves, and the phone acts as that person with their current role. |
| `edition.enterprise.deviceTokenMaxAgeDays` | `ENTERPRISE_DEVICE_TOKEN_MAX_AGE_DAYS` | `90` (the default): how many days, from 1 to 3650, a phone keeps its token after its person last paired it or signed in on it (PRD-277 US-601). There is no "off". |
| `edition.enterprise.models.provider` | `ENTERPRISE_LLM_PROVIDER` | Empty (unlocked, the default), `bedrock` (PRD-284 US-201) or `own_server` (PRD-285 US-302). `bedrock` locks the install to AWS Bedrock via workload identity (`config.AWS_USE_WORKLOAD_IDENTITY: "true"` and `config.AWS_REGION` required); `own_server` locks it to your own model server, named under `ownServer`. All-or-none: leave every field under `models` empty when `provider` is empty. |
| `edition.enterprise.models.chat.foundationModels`, `chat.inferenceProfiles` | `ENTERPRISE_ALLOWED_MODELS` | Direct Bedrock chat model IDs (without a profile prefix, e.g. `amazon.nova-lite-v1:0`) and geographic inference profile IDs (starting with `us.`, `eu.`, `apac.`, `au.`, `jp.` or `global.`). Combined and deduplicated into a comma-separated allowlist. At least one entry is required when locked; embedding model IDs (`amazon.titan-embed-*`, `cohere.embed-*`) are refused here. |
| `edition.enterprise.models.default` | `ENTERPRISE_DEFAULT_MODEL` | Default chat model ID (must be in `chat`). Required when `chat` lists more than one model; defaults to the sole entry when length is 1. |
| `edition.enterprise.models.system` | `ENTERPRISE_SYSTEM_MODEL` | System LLM model ID (must be in `chat`). Optional; defaults to `default`. |
| `edition.enterprise.models.embedding` | `ENTERPRISE_EMBEDDING_MODEL`, `EMBEDDING_PROVIDER`, `EMBEDDING_MODEL`, `VECTOR_STORE_DIMENSIONS`, `S3_VECTORS_DIMENSION`, `FIELD_EMBEDDING_DIM` | Required when `provider` is `bedrock`. Currently supports `amazon.titan-embed-text-v2:0` (1024 dimensions), automatically deriving all PRD-278 US-501 embedding and vector dimension settings. Empty when `provider` is `own_server`. |
| `edition.enterprise.models.ownServer.address` | `OWN_MODEL_BASE_URL` | Required when `provider` is `own_server`, and empty otherwise. Your own model server's address, `http` or `https`, with `/v1` where the server needs it. No user name or password, `?` part, `#` part or whitespace in it: a key goes in the Secret as `OWN_MODEL_API_KEY`. |
| `edition.enterprise.models.ownServer.models` | `OWN_MODEL_MODELS`, `ENTERPRISE_ALLOWED_MODELS` | Required when `provider` is `own_server`: at least one model, each with `id` (the server's own name for it, given once, no whitespace or comma) and `contextWindow`, and optionally `maxOutputTokens`, `tools` and `vision`. Rendered as one JSON list on one line (`model_id`, `context_window`, `max_output_tokens`, `supports_functions`, `supports_vision`), a key left out when its value is not given; the ids are the allowed models. Numbers and `true`/`false` unquoted. `default` and `system` name one of the ids. |
| `edition.enterprise.models.ownServer.embedding.model`, `.dimension` | `ENTERPRISE_EMBEDDING_MODEL`, `EMBEDDING_PROVIDER=own_server`, `EMBEDDING_MODEL`, `OWN_MODEL_EMBEDDING_DIMENSION`, `VECTOR_STORE_DIMENSIONS`, `S3_VECTORS_DIMENSION`, `FIELD_EMBEDDING_DIM` | Both required when `provider` is `own_server`: the embedding model on your server and the size of its vectors, a whole number, never guessed. |
| `edition.enterprise.models.ownServer.embedding.address` | `OWN_MODEL_EMBEDDING_BASE_URL` | Optional: an embedding server at another address. Empty: the chat address. Its key goes in the Secret as `OWN_MODEL_EMBEDDING_API_KEY`. |

The hosted services are off by default: an enterprise install calls none of Automatos's hosted
services until you switch one on. Each is `true` or `false`, written without quotes; rendering
stops on any other value, on a name under `hostedServices` the chart does not know, on a service
switched on without the one it needs, and on any of the three settings in `config`. One never
switches on another. Switching one off stops its requests only: what the install already pulled
or brought (revoked themes and signing keys, Cloud themes and items) stays and still applies.
The chart gives `cloudSync` to the enterprise web container too, as `ENTERPRISE_CALLS_CLOUD_SYNC`:
browsers load Cloud screenshots from Automatos Cloud only while it is on, and the web app's content
security policy allows that one source only then (PRD-277 D-12).
What each one sends and brings back, and what an install gives up with it off, is in
[the deployment docs](../../docs/deployment-infrastructure/kubernetes-helm-chart.md#automatoss-hosted-services-in-the-enterprise-edition).

Device pairing is off by default. `devicePairing` is `true` or `false`, written without quotes;
rendering stops on any other value and on `ENTERPRISE_DEVICE_PAIRING` in `config`. With it off,
no phone pairs, every paired phone's token is refused, and the discovery document offers phones
sign-in only. The first time the install starts as an edition other than the one it last started
as, or with pairing switched off after it was on, the API revokes every paired phone, so a phone
paired under the local edition never carries into the enterprise edition; switching pairing back
on brings none back. Change the edition or this setting with the pods of the earlier
configuration stopped.

A phone's token lives at most `deviceTokenMaxAgeDays` days, 90 by default, counted from the last
time its person paired it or signed in on it; a token rotation does not restart the count. The
first request after that is refused, the phone is removed and that is recorded in the audit log
once, and its person signs in on the phone or pairs it again. The value is a whole number from 1
to 3650, written without quotes; rendering stops on any other value and on
`ENTERPRISE_DEVICE_TOKEN_MAX_AGE_DAYS` in `config`. On an upgrade, a phone whose person last paired
it or signed in on it longer ago than that is removed at its next request.
Until that request, Settings lists the phone as expired and no push is sent to it.

Signing in on a phone needs the provider to return `auth_time` in the ID token when the phone asks
for a fresh sign-in, no earlier than 60 seconds before the sign-in's start: Entra's optional claim, Google's
project setting "Session age claims", Cognito's managed login (the PRD's §5.9). Without it every phone sign-in is refused and
the app is told `sign_in_refused`; the reason is recorded in the `auth:sign_in_refused` audit row
and in the API's warning log line. Such a phone pairs with a code from Settings instead.

The client secret goes in the Secret as `OIDC_CLIENT_SECRET`, never in values. The
session clocks (`SESSION_IDLE_MINUTES`, `SESSION_ABSOLUTE_HOURS`), the claim names
(`OIDC_CLAIM_SUBJECT`, `OIDC_CLAIM_EMAIL`, `OIDC_CLAIM_NAME`,
`OIDC_CLAIM_EMAIL_HOLDS_ONLY_VERIFIED_ADDRESSES`) and
the pending sign-in limits (`OIDC_PENDING_SIGN_INS_MAX`, `OIDC_PENDING_SIGN_INS_PER_ADDRESS`)
have working defaults and go in `config` when you change them; the API checks them at start.
Choose `OIDC_CLAIM_SUBJECT` before the first sign-in. It names the claim that identifies each
person: one unique to that person, that never changes, is never reused and that the person cannot
edit. The API refuses to start with a claim it knows cannot be that, but cannot check one it does
not know. Changing it later makes everyone's next sign-in a first sign-in: a person already linked
under `sub` is refused (audited `subject_claim_changed`), and anyone else is made a new person
unless the email rule refuses them. A change from another claim to `sub`, or between two other
claims, is not detected (PRD-277 §5.10).

`OIDC_CLAIM_GROUPS`, also in `config`, names the claim that holds a person's groups. A workflow can then ask a group for
approval. It is empty by default, and then no group is read or kept.
The session cookie's name and the CSRF header's are fixed in the enterprise web image, so
`config` may not change them. Nor may it set `FORWARDED_ALLOW_IPS`: the API reads the
caller's address from `clientIpHeader` and `clientIpProxyCount`, and leaves the server's own
forwarded-header handling trusting only its own host.

At the provider, register the sign-in callback `<publicUrl origin>/api/v1/auth/oidc/callback`
and the address after sign-out `<publicUrl origin>/sign-in`; the install notes print both.
Each provider's registration, claims and matching values are in
[Enterprise Sign-In with OIDC](../../docs/authentication-multi-tenancy/enterprise-sign-in-oidc.md),
with a guide for Microsoft Entra ID, Google Workspace, Okta, Keycloak and Amazon Cognito.
Turn the ingress on (`ingress.enabled`, `ingress.host` the host of `publicUrl`, and `ingress.tls`):
the enterprise web app calls the API on its own origin, and the session cookie is a
`__Host-` cookie, sent over https only.

Example values:

```yaml
edition:
  authEdition: enterprise
  enterprise:
    publicUrl: https://automatos.example.com
    clientIpHeader: X-Real-IP
    bootstrapAdmins: email:admin@example.com
    oidc:
      issuer: https://id.example.com/realms/automatos
      clientId: automatos
ingress:
  enabled: true
  host: automatos.example.com
```

Behind an AWS application load balancer, which appends the connecting address to
`X-Forwarded-For`, name that header and say how many of your own proxies append to it:

```yaml
edition:
  enterprise:
    clientIpHeader: X-Forwarded-For
    clientIpProxyCount: 1   # 2 with a content network in front of the load balancer
```

The count is for proxies that append, the load balancer's default mode (`append`). One that
replaces the header with the address it saw leaves that one value: count it as 1, or name a
header it sets. One that passes the header on unchanged (`preserve`) adds nothing: leave it out of
the count. With the load balancer in `remove` mode the header never arrives: name another.
Behind ingress-nginx with its default settings, which sets `X-Forwarded-For` and `X-Real-IP` to the
address it saw and passes on the `X-Forwarded-For` it received as `X-Original-Forwarded-For`, name
`X-Original-Forwarded-For` and count the proxies in front of ingress-nginx.

### Install-wide Bedrock model lock (`edition.enterprise.models`)

`edition.enterprise.models` (PRD-284 US-201) locks an enterprise install to AWS Bedrock models and
embeddings on first boot, mirroring `automatos-enterprise`'s `workload_roles.models` shape. It is
read only when `edition.authEdition` is `enterprise` and rendered into both the API and the
migration Job.

- **Unlocked by default.** When `models.provider` is empty, nothing is rendered. Rendering stops if
  any of `chat.foundationModels`, `chat.inferenceProfiles`, `default`, `system`, `embedding` or a
  value under `ownServer` is set while `provider` is empty (all-or-none lock).
- **Bedrock workload identity required.** Setting `models.provider: bedrock` requires
  `config.AWS_USE_WORKLOAD_IDENTITY: "true"` and a non-empty `config.AWS_REGION` (not
  `AWS_DEFAULT_REGION`). A `provider` other than `bedrock`, `own_server` (the next section) or
  empty is refused.
- **Direct models vs geographic inference profiles.** Put direct foundation models (such as
  `amazon.nova-lite-v1:0`) in `chat.foundationModels` and geographic inference profiles (starting
  with `us.`, `eu.`, `apac.`, `au.`, `jp.` or `global.`) in `chat.inferenceProfiles`. Every model
  ID (and the remainder after an inference profile's geo prefix) must match
  `^[a-z0-9-]+\.[A-Za-z0-9.:_-]+$` (no wildcards, whitespace, commas or double geo prefixes).
  Rendering stops on a profile prefix in `foundationModels`, on a missing or non-canonical prefix in
  `inferenceProfiles`, on any embedding model ID (`amazon.titan-embed-*`, `cohere.embed-*`) in
  `chat`, and on a regional prefix that does not match `config.AWS_REGION` (`eu.` → `eu-*`,
  `us.` → `us-*`, `apac.` → `ap-*`, `au.` → `ap-southeast-*`, `jp.` → `ap-northeast-*`; `global.`
  is allowed in any region).
- **Default, system and embedding models.** When the combined `chat` list has one model, `default`
  may be left empty and defaults to that entry; with more than one model, `default` is required.
  `system` defaults to `default`. Both must appear in `chat`. `embedding` is required when locked
  (currently `amazon.titan-embed-text-v2:0`) and derives `EMBEDDING_PROVIDER=bedrock`,
  `EMBEDDING_MODEL`, `VECTOR_STORE_DIMENSIONS=1024`, `S3_VECTORS_DIMENSION=1024` and
  `FIELD_EMBEDDING_DIM=1024`.
- **No conflicting raw `config` keys.** In the enterprise edition, `ENTERPRISE_LLM_PROVIDER`,
  `ENTERPRISE_ALLOWED_MODELS`, `ENTERPRISE_DEFAULT_MODEL`, `ENTERPRISE_SYSTEM_MODEL` and
  `ENTERPRISE_EMBEDDING_MODEL` are always refused in `config`. When `models.provider` is set, raw
  `config` keys `LLM_PROVIDER`, `LLM_MODEL`, `EMBEDDING_PROVIDER`, `EMBEDDING_MODEL`,
  `VECTOR_STORE_DIMENSIONS`, `S3_VECTORS_DIMENSION`, `FIELD_EMBEDDING_DIM` and
  `AWS_BEARER_TOKEN_BEDROCK` are also refused.

Example locked Bedrock values (EU region):

```yaml
edition:
  authEdition: enterprise
  enterprise:
    models:
      provider: bedrock
      chat:
        foundationModels:
          - amazon.nova-lite-v1:0
        inferenceProfiles:
          - eu.anthropic.claude-haiku-4-5-20251001-v1:0
      default: eu.anthropic.claude-haiku-4-5-20251001-v1:0
      system: amazon.nova-lite-v1:0
      embedding: amazon.titan-embed-text-v2:0
config:
  AWS_USE_WORKLOAD_IDENTITY: "true"
  AWS_REGION: eu-north-1
```

### Install-wide lock on your own model server (`edition.enterprise.models.ownServer`)

`models.provider: own_server` (PRD-285 US-302) locks an enterprise install to a model server you
run, one that answers the OpenAI protocol. `chat`, `default`, `system` and `embedding` keep their
meaning: the allowed chat models are the ids under `ownServer.models`, `default` and `system` name
one of them, and the embedding model is `ownServer.embedding.model`. Amazon Bedrock's
`chat.foundationModels`, `chat.inferenceProfiles` and `embedding` stay empty, and no AWS setting
is needed.

- **What the API and the migration Job are given.** `ENTERPRISE_LLM_PROVIDER=own_server`,
  `ENTERPRISE_ALLOWED_MODELS` (the ids, joined with commas), `ENTERPRISE_DEFAULT_MODEL` (the sole
  id when there is one), `ENTERPRISE_SYSTEM_MODEL` (`default` when empty),
  `ENTERPRISE_EMBEDDING_MODEL`, `EMBEDDING_PROVIDER=own_server`, `EMBEDDING_MODEL`,
  `VECTOR_STORE_DIMENSIONS`, `S3_VECTORS_DIMENSION` and `FIELD_EMBEDDING_DIM` (each the declared
  size, so the vector stores take the server's vectors), `OWN_MODEL_BASE_URL`, `OWN_MODEL_MODELS`,
  `OWN_MODEL_EMBEDDING_BASE_URL` (only when `ownServer.embedding.address` is set) and
  `OWN_MODEL_EMBEDDING_DIMENSION`.
- **The keys.** `OWN_MODEL_API_KEY` and `OWN_MODEL_EMBEDDING_API_KEY` are optional keys of the
  Secret `existingSecret` names, read by the API and the migration Job in every edition, locked or
  not. Rendering stops while either is in `config`.
- **Rendering stops** on: `own_server` with no address or no models; an address that is not `http`
  or `https` with a host, or that holds a user name before the host, a `?` part, a `#` part or
  whitespace (a key goes in the Secret); a model with no `id` or no `contextWindow`, an id given
  twice, holding whitespace, a comma or a control character, or longer than 255 characters, a size
  that is not a whole number written without quotes or is above 10,000,000, a `maxOutputTokens`
  that is not less than `contextWindow`, `tools` or `vision` that is not `true` or `false`; more than one
  model and no `default`; a `default` or `system` that is not one of the ids; no embedding model, an
  embedding model with no dimension, or a dimension with no model; `chat` or `embedding` set; any
  `ownServer` value set while `provider` is `bedrock` or empty; a key under `ownServer` the chart
  does not read; and `OWN_MODEL_BASE_URL`, `OWN_MODEL_MODELS`, `OWN_MODEL_EMBEDDING_BASE_URL` or
  `OWN_MODEL_EMBEDDING_DIMENSION` in `config`, besides the `config` names any lock refuses.
- **Room to read: judged by the API at start.** The chart does not check that each model leaves
  room to read, because that rule's two settings, `OWN_MODEL_MIN_INPUT_TOKENS` and
  `CONTEXT_FIT_MARGIN`, can be changed in `config`. The API makes that judgement when it starts,
  and refuses to start with a message that names the model. By default a model must leave 24,000
  tokens to read after its answer and a 5% margin, so with the default answer size (a quarter of
  the window, at most 4,096 tokens) the smallest window is about 29,600 tokens.
- **What the API may call.** The chart adds an ingress-only `NetworkPolicy` for Qdrant when
  `qdrant.enabled` is true (unless `qdrant.networkPolicy.enabled=false`), and limits no pod's
  outbound calls. Where your cluster does, allow the API's pods to reach the model server's
  address and port, and the embedding server's.
- **Unlocked.** An install that is not locked needs none of this: leave `ownServer` empty and set
  `OWN_MODEL_BASE_URL` and `OWN_MODEL_MODELS` (one JSON list on one line) in `config`, with the key
  in the Secret as above.

Example locked values:

```yaml
edition:
  authEdition: enterprise
  enterprise:
    models:
      provider: own_server
      default: gemma-4-26b-it
      ownServer:
        address: http://model-server.models.svc:8000/v1
        models:
          - id: gemma-4-26b-it
            contextWindow: 32767
            maxOutputTokens: 4096
            tools: true
            vision: false
          - id: gpt-oss-20b
            contextWindow: 131072
        embedding:
          model: nomic-embed-text
          dimension: 768
```

The models' sizes, the smallest size accepted and the embedder's size are explained in
[Run agents on your own model server](../../docs/deployment-infrastructure/your-own-model-server.md).

## The worker in a namespace of its own

`worker.namespace` puts the worker in a namespace other than the release's, so it can have its own pod security level, network rules and quotas. A Secret, a ServiceAccount and a PersistentVolumeClaim belong to one namespace, and the chart never creates a namespace, so you provide, before `helm install`:

1. **The namespace**, with the pod security labels you want (`restricted` passes).
2. **The worker's Secret** in it, named in `worker.existingSecret`: `DATABASE_URL`, `REDIS_URL` and `WORKER_INTERNAL_TOKEN` (the same token as in `existingSecret`), and any of `ANTHROPIC_API_KEY`, `CLAUDE_CODE_OAUTH_TOKEN` and `OTEL_EXPORTER_OTLP_HEADERS` the worker uses.
3. **Two claims on one file system**: `workspaces.api.existingClaim` in the release's namespace, `workspaces.worker.existingClaim` in the worker's. A claim the chart made would be a disk of its own, so the chart makes none here: bind both to the same storage, for example two PersistentVolumes on one NFS export or file share, each with a `claimRef` to its claim. The storage must give uid 1000 or group 1000 write access (the worker writes, the API reads).
4. With `database.caConfigMap`: a ConfigMap of that name in the worker's namespace too.
5. With `serviceAccount.create=false`: the account `serviceAccount.worker.name` names, in the worker's namespace.

With `serviceAccount.create=true` the chart creates the worker's account in the worker's namespace. The API reaches the worker across the namespaces on port 8081: a network policy you add must allow it.

Rendering stops with a message on a combination that cannot work:

- `worker.namespace` that is not a valid namespace name;
- `worker.namespace` starting `kube-` (Kubernetes' own system namespaces, `kube-system` among them);
- `worker.namespace` set (and not the release's) without `worker.existingSecret`;
- `worker.namespace` set (and not the release's) without `workspaces.api.existingClaim` or without `workspaces.worker.existingClaim`.

## The memory store

`qdrant.enabled=true` installs Qdrant for agent memory (PRD-280 US-601), as the compose file runs it: one copy, from the same image, pinned by digest, in the release's namespace.

- **What the API is given.** `QDRANT_URL=http://<fullname>-qdrant:6333`, set by the chart; rendering stops while `config.QDRANT_URL` is also set, so the API never has two. `QDRANT_API_KEY` from the Secret, required. The migration Job gets neither: its migrations and seeds never call the store.
- **The key.** Required while `qdrant.enabled` is true, and not read while it is off. The store requires it on every request but its health checks, and the API sends it. It is read from the Secret only, never a value or a ConfigMap, and the install notes never print it. It crosses the cluster network over plain HTTP, from the API's pod to the store's.
- **A missing or empty key.** Without `QDRANT_API_KEY` in the Secret, the store's pod and each new API pod stay in `CreateContainerConfigError`, and `kubectl -n <namespace> describe pod <pod>` shows the event `couldn't find key QDRANT_API_KEY in Secret <namespace>/<secret>`. The migration Job does not read the key, so it still runs first; the API's rollout replaces one pod at a time (`maxSurge: 0`), so with one replica the API is down until the key is added. With the key present but empty, the store's container exits at start and its log says `QDRANT_API_KEY in the Secret <secret> is empty`.
- **Rotating the key.** Pods read it at start: after changing it in the Secret, restart both the store and the API, `kubectl -n <namespace> rollout restart statefulset/<fullname>-qdrant deploy/<fullname>-api`. Until both have restarted, the API's requests to the store are refused.
- **Its account.** `<fullname>-qdrant` (`serviceAccount.qdrant`), with no token for the cluster's own API.
- **How it runs.** As uid 1000, no capability, no privilege escalation, the runtime's default system-call filter and a read-only root: Qdrant's own documentation runs its image this way, with `/qdrant/storage` and `/qdrant/snapshots` on volumes. It passes "restricted". The container checks the key, then runs the image's own command, `./entrypoint.sh`, unchanged. The image is pulled from its public registry, Docker Hub, unless `qdrant.image.repository` names a mirror of your own.
- **What it mounts.** Its disk at `/qdrant/storage`; scratch `emptyDir`s at `/qdrant/snapshots` and `/qdrant/init` ([`PRD-280-US-103-WRITE-PATHS.md`](../../docs/PRDS/PRD-280-US-103-WRITE-PATHS.md), section 5). The API's daily snapshot job (`MEMORY_SNAPSHOT_*` in `config`) copies each snapshot to object storage; the copy on the scratch volume goes with the pod. A snapshot can be as large as the data: `qdrant.snapshots.sizeLimit` caps the scratch volume, and a pod that goes over it is evicted.
- **What it calls.** Nothing: the chart turns off the usage statistics Qdrant otherwise sends to its makers (`QDRANT__TELEMETRY_DISABLED`), and a single store needs no connection out of the cluster, so a network rule that denies all of its egress costs nothing. Its Service offers port 6333 only.
- **Who may call it.** When `qdrant.enabled` is true (unless `qdrant.networkPolicy.enabled=false`), the chart renders an ingress-only `NetworkPolicy` named `<fullname>-qdrant` that selects the Qdrant pod and allows TCP 6333 strictly from this release's API pods. TCP 6334 (gRPC) and all ports other than TCP 6333 are denied from all pods (including API pods), and all other pods (in-namespace and cross-namespace) are denied; outbound calls are not restricted. Upgrading an existing `qdrant.enabled=true` install with `--reuse-values` enables this `NetworkPolicy` automatically (an omitted `qdrant.networkPolicy` defaults to enabled). On CNIs with strict host-firewall enforcement that block kubelet probes, set `qdrant.networkPolicy.enabled=false` as an escape hatch. For ad-hoc admin or debug access, use `kubectl -n <namespace> port-forward svc/<fullname>-qdrant 6333:6333` or run the request from an API pod.
- **Its disk is kept.** The claim, `storage-<fullname>-qdrant-0`, is made by the StatefulSet from its template, so it is not one of the release's objects and `helm uninstall` leaves it; the StatefulSet's own policy (`persistentVolumeClaimRetentionPolicy`, `Retain` when it is deleted or scaled down) keeps it too. An install under the same release name in the same namespace mounts it again. To remove it on purpose, after `helm uninstall`: `kubectl -n <namespace> delete pvc storage-<fullname>-qdrant-0`. Whether the disk behind it is then deleted is the storage class's reclaim policy.
- **Its disk's settings are fixed.** A StatefulSet's claim template cannot change, so changing `qdrant.storage.size`, `.storageClass` or `.accessModes` after the first install makes the upgrade fail. Put the value back to upgrade. To grow the disk, expand the claim itself (`kubectl -n <namespace> patch pvc storage-<fullname>-qdrant-0`, where the storage class allows expansion) and leave `qdrant.storage.size` as it was. For a new class or access mode: take a snapshot, uninstall the store (`qdrant.enabled=false`), delete the claim, and turn it on again with the new values, then restore the snapshot (`docs/runbooks/DR-qdrant.md`).
- **Turning it off.** `qdrant.enabled=false` removes the store's StatefulSet and Service and keeps its disk. The API goes back to `config.QDRANT_URL`, empty by default, so memory is then off.

## More than one API replica

Set `api.replicas` to 2 or more, with a data volume every replica can mount:

```yaml
api:
  replicas: 2
  data:
    storageClass: <a class that offers ReadWriteMany>
    accessModes: [ReadWriteMany]
```

Choose it at install: a claim's access modes can't change afterwards, and rendering stops for more than one replica on `ReadWriteOnce` or `ReadWriteOncePod`.

- **Every replica answers requests and runs queued work.** One of them, the holder of a lock in PostgreSQL, also runs the schedules (heartbeats, Playbook schedules, missions) and polls the channels connected in polling mode. The others try the lock every `SCHEDULER_LEADER_CHECK_SECONDS` (5 by default), and one takes over when the holder goes: within seconds of a stopped pod, and in about a minute when its machine dies without closing the connection.
- **Uploads, generated documents, templates and brand files are shared,** on the data volume. With `api.data.enabled=false` each replica has files the others can't open, so keep the volume on.
- **Each replica keeps these to itself,** and loses them when its pod is replaced, as a single replica does: the clones of skill repositories added from Git (so a skill's extra files open, and its repository updates or rolls back, only on the replica that cloned it; its instructions are in the database), the SSH host keys it has seen, and the decision shadow log.
- **Rate limits are counted in each process,** so two replicas allow up to twice the configured rate.
- **Two messages sent to one chat at the same moment** wait for each other within a process only. On two replicas both can run at once, and the second may not have the first one's reply in front of it.

CI installs one replica on shared storage, raises it to two, checks that each reads the other's files and that one runs the schedules, then kills that one and waits for the other to take over (`deploy/kind/strict.sh replicas`). It runs on one node, so it does not show the loss of a machine.

## Command isolation (sandbox runner)

`sandboxRunner` (off by default) would run the worker's commands in one pod per workspace, started by `services/sandbox-runner` with its `k8s_sandbox_runner` backend, instead of in the worker's own container. **Leave it off.** The runner's Kubernetes backend has no pod-exec bridge yet (`services/sandbox-runner/main.py` builds it without one): it can create and delete a workspace's pod but cannot run a command in it, so with it on every workspace command fails closed with HTTP 503 (`sandbox_unavailable: true`). The values and the template exist so the wiring can be reviewed. Off, nothing renders, the worker gets none of the settings, and it runs commands in its own container, as before. Hosted runs no runner. What the isolation does, and every setting: [`docs/workspace-execution/security-sandboxing.md`](../../docs/workspace-execution/security-sandboxing.md#optional-command-isolation-sandbox-runner).

- **What renders when on.** A Deployment and a Service (port 8090) named `<fullname>-sandbox-runner` in the release's namespace; the worker gets `SANDBOX_RUNNER_URL` (that Service), `SANDBOX_WORKSPACE_IMAGE` and `SANDBOX_RUNNER_TOKEN`.
- **Required when on.** `sandboxRunner.image.repository` (no registry publishes the runner's image: build `services/sandbox-runner` and push it), `sandboxRunner.serviceAccountName`, `sandboxRunner.workspaceImage` (by digest), and `SANDBOX_RUNNER_TOKEN`, the same value, in both the chart's Secret and the worker's.
- **Its account.** The chart creates none. The one you name needs `pods` (create, get, delete) and `pods/exec` in `sandboxRunner.sandboxNamespace`; `services/sandbox-runner/manifests/rbac.yaml` is a reference. Unlike the chart's own accounts, it mounts a token for the cluster's API: the runner calls it to manage the pods.
- **The namespace.** A pod mounts only a claim in its own namespace, and each workspace pod mounts the worker's workspaces claim (`subPath: <workspace_id>`). So `sandboxRunner.sandboxNamespace` must hold that claim; empty, it is the worker's namespace.

## Upgrading to 0.11.0

- **`WORKER_INTERNAL_TOKEN` is required in `existingSecret` whenever `worker.enabled` is true** (the worker now fails closed without a shared token in hosted/chart deployments). Before upgrading from 0.10.0 on a single-Secret install that omitted it, add `WORKER_INTERNAL_TOKEN` (e.g. `openssl rand -hex 24`) to `existingSecret` — otherwise the pre-upgrade migration Job will wait in `CreateContainerConfigError` before touching running pods.
- **The chart can install the memory store** (`qdrant.enabled`, PRD-280 US-601; [The memory store](#the-memory-store)). Off by default, and nothing changes while it is off. Before turning it on, add `QDRANT_API_KEY`, not empty, to the Secret (e.g. `openssl rand -hex 24`): the store and the API need it to start ([The memory store](#the-memory-store) shows what a missing key looks like). Turning it on with a Qdrant of your own in `config.QDRANT_URL` stops the render: remove `QDRANT_URL` from `config`, and move `QDRANT_API_KEY` from `config`, if it is there, to the Secret. Memories in your own Qdrant are not copied into the new store; restore a snapshot (`docs/runbooks/DR-qdrant.md`) to bring them.
- **The local edition gets one change: one extra ingress path.** With `ingress.enabled`, exactly `/.well-known/automatos.json`, the discovery document a phone reads, now goes to the API (`pathType: Exact`), between `/ws` and the web app's `/`. Before, the web app answered it. In the enterprise edition it offers phones sign-in and, while device pairing is on, pairing, every address in it the install's public address (PRD-277 US-602). The rest of `/.well-known/` stays the web app's, and `/exports/`, `/health`, `/metrics` and `/docs` are not routed. With the ingress off (the default) nothing changes but the chart's version label (`charts/automatos/tests/default_render_test.yaml` pins the default render).
- **The enterprise edition can be installed** (`edition.authEdition=enterprise`, PRD-277). It needs, before `helm install`:
  - `OIDC_CLIENT_SECRET` in the Secret `existingSecret` names: the API does not start without it;
  - `edition.enterprise.publicUrl`, `clientIpHeader`, `oidc.issuer` and `oidc.clientId`: rendering stops, naming the value, while one is missing or is one the API would refuse;
  - behind proxies that append to the client address header, `edition.enterprise.clientIpProxyCount`: how many of your own proxies append to it (1 behind one AWS application load balancer with `clientIpHeader: X-Forwarded-For`). Rendering stops while `clientIpHeader` is `X-Forwarded-For` or `X-Original-Forwarded-For` and the count is empty, while the count is not a plain whole number from 1 to 8, while a count is set with no `clientIpHeader`, while `clientIpHeader` is `Forwarded`, and while `config` sets `FORWARDED_ALLOW_IPS`;
  - the application registered at your identity provider with the two addresses the install notes print;
  - the ingress on, on the host of `publicUrl`, with TLS, so the web app and the API answer on one origin;
  - for a provider with a private certificate, a ConfigMap with its CA (`edition.enterprise.oidc.caConfigMap`);
  - TLS to PostgreSQL that checks the server (PRD-278 D-6): `database.sslmode=verify-full` and `database.caConfigMap`, a ConfigMap holding the CA file that signed the database server's certificate. Rendering stops without both, and the API refuses to start without `DATABASE_SSLMODE=verify-full`;
  - to call any of Automatos's hosted services, each switched on under `edition.enterprise.hostedServices` (`themeRevocations`, `cloudSync`, `cloudItems`; all off by default, so nothing is called until you do).
  The chart then runs the enterprise web image (`frontend.enterpriseImage`), gives it `BACKEND_INTERNAL_URL`, `MEDIA_ORIGINS` (`frontend.mediaOrigins`) and `ENTERPRISE_CALLS_CLOUD_SYNC` (`edition.enterprise.hostedServices.cloudSync`), and gives the API and the migration Job the settings in [The enterprise edition](#the-enterprise-edition).
- **`edition.authEdition` must be exactly `local`, `enterprise` or `saas`**, in lower case with no spaces; rendering stops on any other spelling. 0.10.0 documented `local` alone and rendered any value.
- **`config` refuses `OIDC_CLIENT_SECRET` in every edition**: a secret is never a chart value. In the enterprise edition it also refuses each setting the chart sets (including the three `ENTERPRISE_CALLS_*` hosted service settings and the five `ENTERPRISE_LLM_PROVIDER`, `ENTERPRISE_ALLOWED_MODELS`, `ENTERPRISE_DEFAULT_MODEL`, `ENTERPRISE_SYSTEM_MODEL` and `ENTERPRISE_EMBEDDING_MODEL` model-lock settings) and `SESSION_COOKIE_NAME` and `SESSION_CSRF_HEADER`. When `edition.enterprise.models.provider` is set, `config` also refuses `LLM_PROVIDER`, `LLM_MODEL`, `EMBEDDING_PROVIDER`, `EMBEDDING_MODEL`, `VECTOR_STORE_DIMENSIONS`, `S3_VECTORS_DIMENSION` and `FIELD_EMBEDDING_DIM`. With `bedrock` it also refuses `AWS_BEARER_TOKEN_BEDROCK` and requires `config.AWS_USE_WORKLOAD_IDENTITY: "true"` and `config.AWS_REGION` (not `AWS_DEFAULT_REGION`); with `own_server` it refuses `OWN_MODEL_BASE_URL`, `OWN_MODEL_MODELS`, `OWN_MODEL_EMBEDDING_BASE_URL` and `OWN_MODEL_EMBEDDING_DIMENSION`, which the chart sets from `ownServer`.
- **The API and the migration Job read `OWN_MODEL_API_KEY` and `OWN_MODEL_EMBEDDING_API_KEY` from the Secret** (PRD-285 US-302), as optional keys, in every edition: a pod starts without them. `config` refuses both. With either in `config` before, rendering now stops: move it to the Secret under the same key.
- **The API and the migration Job read `AUDIT_SIGNING_KEY` and `AUDIT_SIGNING_KEYS_PREVIOUS` from the Secret** (PRD-313 US-204), as optional keys, in every edition. `config` refuses both. Add `AUDIT_SIGNING_KEY` to have the rows of the audit log signed: without it they are kept, and not signed.
- **A released chart names one web image per published edition**, each by digest: `frontend.image` (local) and `frontend.enterpriseImage` (enterprise).
- **`config.LOG_FORMAT` reaches the worker too** (PRD-282 US-303): set to `json`, the API and the worker each write one JSON record per line; the migration Job is given it as well, but the migration tool's own output stays text. Unset, nothing in the render changes. The API now honours `config.LOG_LEVEL` (`INFO` by default), which it ignored before: check yours before upgrading, since `DEBUG` now writes debug lines and is for a development install. Rendering now stops on a `LOG_LEVEL` or `LOG_FORMAT` the code does not read.
- **A stopping API gives its open connections 5 seconds** (`UVICORN_TIMEOUT_GRACEFUL_SHUTDOWN`, which `config` can set). The browser's event streams never close by themselves, so before a pod waited for them until Kubernetes killed it, and its running jobs were cut off.
- **A stopping worker gets 60 seconds** (`terminationGracePeriodSeconds: 60`), not Kubernetes' default of 30, to finish the tasks and requests it runs. With the `Recreate` strategy a rollout can wait that long before the new worker starts.

## Upgrading to 0.10.0

- **The worker runs as uid 1000 from its start, never as root** (PRD-280 US-201). Its pod sets `runAsNonRoot`, `runAsUser: 1000`, `runAsGroup: 1000`, `fsGroup: 1000` and `fsGroupChangePolicy: OnRootMismatch`, and its container adds no capability back (0.9.0 added `CHOWN`, `DAC_OVERRIDE`, `SETGID` and `SETUID`). It passes the "restricted" pod security level.
- **The worker re-owns nothing.** Before, it started as root and re-owned whatever on its volume was not uid 1000's. Now the storage must hand the volume over writable by the pod's group, as it already must for the API's data volume. With storage that honours `fsGroup` (most block-storage and CSI drivers) nothing changes: the kubelet gives the volume to group 1000, and what the 0.9.0 worker wrote is uid 1000's already. With storage that does not (some NFS-style drivers), the worker stops at start with `[entrypoint] uid 1000 cannot write /workspaces…`: give the volume's files to uid 1000 or group 1000 on the storage side, or use a storage class that honours `fsGroup`.
- **The chart needs a worker image from this release or later.** The image now starts as uid 1000, and its entrypoint knows it. An older worker image, started as uid 1000 by this chart, stops at its drop to the worker (`setpriv` cannot set groups without root). Upgrade the image with the chart: leave `worker.image.tag` and `worker.image.digest` empty, or pin a build from this release.
- **The worker image starts as uid 1000 everywhere, not only under this chart.** Anything else that starts it on a volume owned by root must now start it as root to keep the old behaviour: `user: "0:0"` in compose (the repository's compose file sets it), `docker run --user 0`, or on Railway `RAILWAY_RUN_UID=0` on the worker's service. Set that **before** an image from this release is deployed; set earlier it changes nothing, as the older image already starts as root. If it is missing, the worker prints `[entrypoint] uid 1000 cannot write /workspaces…` and exits 1 before it starts, touching no file.
- **The worker can have a namespace of its own** (PRD-280 US-202), so it can have its own pod security level and rules: set `worker.namespace`. Nothing changes unless you set it: with `worker.namespace`, `worker.existingSecret`, `workspaces.api.existingClaim` and `workspaces.worker.existingClaim` all empty, the chart renders what 0.9.0 did, but for the worker's start above and the chart's version label (`charts/automatos/tests/default_render_test.yaml` pins it). See "The worker in a namespace of its own" below for what you provide.
- **The worker can read a Secret of its own** (`worker.existingSecret`), in any namespace. It then reads no key from `existingSecret`, and `WORKER_INTERNAL_TOKEN` becomes a required key of both Secrets, the same value in each, so the two sides always share it: a pod whose Secret lacks it does not start (`CreateContainerConfigError`).
- **Each side of the agent-files volume can be given a claim that already exists** (`workspaces.api.existingClaim`, `workspaces.worker.existingClaim`). The chart then creates no `<fullname>-workspaces` claim; one it created before is kept (`helm.sh/resource-policy: keep`) and is yours to delete once nothing mounts it.
- **The web app, the worker and the migration Job take placement values, as the API does** (PRD-280 US-203): `nodeSelector`, `tolerations`, `affinity` and `topologySpreadConstraints` under `frontend`, `worker` and `migrations`, and `api.topologySpreadConstraints` beside the API's three. All empty by default: nothing is rendered, and pods are scheduled as before.

## Upgrading to 0.9.0

- **Every container's root file system becomes read-only** (`readOnlyRootFilesystem: true`), with the scratch volumes in the table above. Anything a pod wrote on its own disk outside them now fails with "read-only file system". To keep a component as it was, set its value to `false` (`--set api.readOnlyRootFilesystem=false`, and the same for `frontend`, `worker` and `migrations`).
- **The API's home folder, `/tmp` and `/app/logs` start empty on every new pod,** as the container's own disk already did. The API's pods now set `HOME=/home/automatos`.
- **Values that rendered on 0.8.0 and now stop the render,** with a message that names the value and the way out:
  - with `api.data.enabled=false`, a `DOCUMENT_UPLOAD_DIR` or `DOCUMENT_STORAGE_DIR` in `config` that is not under one of the API's scratch volumes (`/tmp`, `/home/automatos`, `/app/logs`, `/app/documents`; a relative path is under `/app`). Fix it with a path under one of them (`/tmp/uploads`, `/app/documents`), or with `api.readOnlyRootFilesystem=false`;
  - `HOME` in `config`, which the chart now sets for the API. Remove it, or set `api.readOnlyRootFilesystem=false`.
- **Your own paths in `config`** (`WORKSPACE_EXPORT_TEMP_DIR`, `DECISION_SHADOW_LOG_PATH` and the like) must be under a scratch volume or a volume, or set `api.readOnlyRootFilesystem=false`. The chart checks only the two document paths.
- **The migration Job gets an `emptyDir` at `/tmp`,** and the worker one at `/tmp` and one at `/home/worker`.
- **Start-up can take longer.** Python cannot write compiled files (`__pycache__`) to a read-only root, so a module the image does not ship compiled is compiled in memory at every start. The API's image ships its libraries and its start-up modules compiled, and its start-up probe allows five minutes (60 checks, 5 s apart); the worker's image ships its libraries compiled, not its own code.
- **`helm upgrade --reuse-values` does not turn the read-only roots on.** It renders with the values of the release as it was, the old chart's defaults included, so the four new values are unset and each root stays writable as on 0.8.0. `--reset-then-reuse-values` (Helm 3.14 and later) takes the new chart's defaults and then your release's values over them, so the roots become read-only. To be certain either way, set the four values explicitly: `--set api.readOnlyRootFilesystem=true --set frontend.readOnlyRootFilesystem=true --set worker.readOnlyRootFilesystem=true --set migrations.readOnlyRootFilesystem=true` (or `false`).

## Upgrading to 0.7.0

- **Each component gets its own account,** `<fullname>-api`, `-frontend`, `-worker` and `-migrate`, in place of the one `<fullname>` account the API, the web app and the worker shared (`<fullname>` is the prefix the chart puts on every resource's name: the release name, with `-automatos` added unless the release name already contains it (release `demo`: `demo-automatos`)). The upgrade creates the new accounts and deletes the old one.
- **`serviceAccount.name` and `serviceAccount.annotations` are gone.** Rendering stops with a message if either is set: put the name or the annotations on the account that needs them, e.g. `serviceAccount.api.annotations`, and with `serviceAccount.create=false` name your account under each component (`serviceAccount.api.name`, `.frontend.name`, `.worker.name`, `.migrate.name`; they may all name the same one).
- **A cloud role trusts an account by its name** (an IRSA trust policy's subject, an EKS Pod Identity association, a GKE or AKS federated identity, a RoleBinding), so one bound to the old `<fullname>` account now reaches nothing. Bind it to the new account, or keep the old name for the component that needs it: `--set serviceAccount.api.name=<fullname>` (release `demo`: `--set serviceAccount.api.name=demo-automatos`). EKS Pod Identity needs no annotation, so for it rendering does not stop: check before you upgrade.
- **The API no longer mounts a cluster token,** and the migration Job now runs under `<fullname>-migrate` rather than the namespace's `default` account.
- **Every container gets the default system-call filter.** The worker already ran under it. In the API, the web app and the migration Job, a system call the runtime's default profile blocks now fails with an error.

## Upgrading to 0.6.0

- **Move object storage credentials to the Secret.** With `AWS_ACCESS_KEY_ID` or `AWS_SECRET_ACCESS_KEY` in `config`, rendering now stops with a message. Add them to the Secret under the same keys and remove them from `config`.
- **The upgrade creates a 10 Gi claim,** so the cluster needs a default storage class, or set `api.data.storageClass`. With `api.data.enabled=false` the API's files stay on the container's disk.
- **Files already on an API pod's own disk aren't copied** to the new volume. Copy out any you need before upgrading.
- **More than one API replica** needs `api.data.accessModes` set first, or `api.data.enabled=false`. Rendering stops otherwise.

## Pinning the images

`edge`, the default, moves with every main publish and every weekly OS rebuild, so
the chart pulls it `Always`: with `IfNotPresent` each node would keep whichever
`edge` it pulled first, and two pods could run different builds. For a repeatable
install, pin one build instead, and the chart pulls it `IfNotPresent`:

- **A fixed tag:** `--set api.image.tag=sha-1a2b3c4` (and the same for `frontend`
  and `worker`, and for the enterprise edition `frontend.enterpriseImage`). A `sha-<7>`
  tag is never re-pushed.
- **A digest:** `--set api.image.digest=sha256:<64 hex>`. The pod runs
  `repository@digest`; `crane digest` or `docker buildx imagetools inspect` prints
  a tag's digest.
- **At package time:** `helm package charts/automatos --app-version sha-1a2b3c4`
  stamps the chart's `appVersion`, the tag every component uses when its own tag
  and digest are empty.

## Troubleshooting

### Ubuntu 26.04 (k3s / containerd): PostgreSQL cannot start (`Permission denied` in `gosu`/`pg_ctl`)

On Ubuntu 26.04 with `kernel.apparmor_restrict_unprivileged_unconfined=1`,
containerd stacks the AppArmor label (`cri-containerd.apparmor.d//&unconfined`),
which can prevent processes inside a k3s container from signalling each other.
PostgreSQL then fails to start with `Permission denied` from `gosu` or `pg_ctl`,
while Redis and MinIO report healthy.

> This was observed on **k3s (containerd) on Ubuntu 26.04.1** and has **not**
> been confirmed for Docker Compose on Ubuntu 26.04.

**Diagnose:**

```bash
kubectl exec <pod> -- cat /proc/1/attr/current
kubectl exec <pod> -- sh -c 'sleep 100 & kill $!'
```

If `/proc/1/attr/current` shows `cri-containerd.apparmor.d//&unconfined` and
`kill` fails with `Permission denied`, this AppArmor restriction is the cause.

**Workaround (host-wide):**

```bash
echo 'kernel.apparmor_restrict_unprivileged_unconfined = 0' | sudo tee /etc/sysctl.d/90-k3s-apparmor.conf
sudo sysctl -p /etc/sysctl.d/90-k3s-apparmor.conf
```

Then recreate the affected pods so they start under the updated sysctl.

> **Security note:** Setting
> `kernel.apparmor_restrict_unprivileged_unconfined = 0` relaxes a **host-wide**
> Ubuntu hardening control. A container-scoped alternative is setting
> `securityContext.appArmorProfile: {type: Unconfined}` on the affected pod or
> container spec (the Automatos Helm chart does not currently expose a value for
> this field).

## Tests

- **Unit tests, no cluster:** `helm unittest charts/automatos` (the
  [helm-unittest](https://github.com/helm-unittest/helm-unittest) plugin). CI runs
  them with `helm lint` and a kubeconform schema check against the oldest and the
  newest supported Kubernetes (`.github/workflows/chart.yml`).
- **An install under a strict namespace, in CI:** `chart.yml`'s `install` job builds
  the four images, installs the chart into a kind cluster with the values in
  `deploy/kind/strict-values.yaml` (its header lists what is on and what is not
  exercised), and checks the pod security level and the read-only roots (above), with
  `deploy/kind/strict.sh`.
- **End to end, on a throwaway kind cluster:** `deploy/kind/e2e.sh cycle 2`
  creates a cluster, loads the images (the API built from your checkout), installs
  with dev PostgreSQL and Redis, runs the checks, upgrades, runs them again and
  deletes the cluster, twice. It also runs an OpenTelemetry Collector on the
  reference config and checks that one request's spans from the API and the worker
  arrive as one trace. It needs Docker, kind, kubectl and helm, and several
  GB of images, so it runs locally, not in CI. `e2e.sh up` keeps the cluster for
  poking at; `e2e.sh down` removes it.
- **The enterprise edition, to keep and test on:** `deploy/kind/enterprise/enterprise.sh up`
  installs a released version on one machine, with a Keycloak to sign in at and a
  PostgreSQL whose certificate is checked. See
  [its README](../../deploy/kind/enterprise/README.md).
