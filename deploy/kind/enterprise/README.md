# The enterprise edition on one machine

`enterprise.sh` installs the enterprise edition on a [kind](https://kind.sigs.k8s.io) cluster, to test it day to day without a cloud account. It uses the same chart and the same published images as an install in a cloud. Test only: one node, throwaway stores and a private certificate.

## Start

```bash
deploy/kind/enterprise/enterprise.sh up 0.20.0     # a release; leave it out for the newest
deploy/kind/enterprise/enterprise.sh module        # the War Room module, its reader and a demo app
deploy/kind/enterprise/enterprise.sh passwords     # where to sign in, and as whom
```

It needs Docker (rootless is fine), kind, kubectl, Helm, openssl, python3 and curl. `.github/workflows/chart.yml` names the versions CI uses.

The install answers at `https://automatos.localhost:9443`, on this machine only, with a certificate your browser will not know. To use it from your other devices over [Tailscale](https://tailscale.com), name this machine's tailnet address on the first `up`, then expose it:

```bash
AUTOMATOS_HOST=machine.your-tailnet.ts.net deploy/kind/enterprise/enterprise.sh up
deploy/kind/enterprise/enterprise.sh expose
```

`expose` uses `tailscale serve`, never Funnel, so only your tailnet reaches it, with a certificate browsers accept. It lasts until `unexpose` or `down`, also while the install is stopped. Where Tailscale refuses your user, they print the commands to run as root.

No model key is set. Add one in **Settings → Models** before you talk to an agent. Saved in the default workspace, it is also the key of the install's own calls (`PLATFORM_KEY_WORKSPACE_ID` in `values.yaml`). Memory and document search need an embedding provider's key too: OpenRouter's, unless you change the provider. Model calls cost what they always cost.

Every feature this install can run is on here, to be tested, whatever its default in Automatos: `values.yaml` lists them, and the few that are left off with the reason. Three things to know:

- **The policy engine enforces.** An action that is destructive, publishes something or reaches an outside service waits for a person's approval, unless the workspace's own policy or autonomy level lets it through.
- **It calls Automatos's own services,** which an enterprise install does not do by default: the list of withdrawn themes, and the catalogue when an admin starts a Sync with Automatos Cloud.
- **Connected apps need a key.** Put it in the file `secrets/automatos/automatos-secrets/COMPOSIO_API_KEY` of the folder below, run `up` again, then restart the API to read it: `kubectl -n automatos rollout restart deploy/automatos-api`, with `KUBECONFIG` set to the `kubeconfig` in that folder.

## Day to day

| Command | |
|---|---|
| `upgrade VERSION` | Moves the install to a release, or to an image tag such as `edge` or `sha-1a2b3c4` with this checkout's chart. The migrations run first. For an install you keep, use `sha-`: a pod that restarts downloads what `edge` names by then, without its migrations. |
| `test` | Signs in as the first admin through Keycloak, and checks what is installed. |
| `stop`, `start` | Stops the cluster to free its memory, and starts it again. The data is kept. |
| `status` | The pods, and what the cluster uses. |
| `down` | Deletes the cluster, its data and its passwords. Only from the state folder the cluster was made from. |

The cluster may use 4 CPUs and 10 GB of memory at most. `KIND_CPUS` and `KIND_MEMORY` change that on the next `up`.

## What it is, next to an install in a cloud

| | Here | In a cloud |
|---|---|---|
| Edition, chart, images | The same | The same |
| Sign-in | Keycloak | The organisation's identity provider |
| Database | PostgreSQL in the cluster, its certificate checked (`verify-full`), Automatos as a role that is no superuser | A managed database, the same way |
| Files | MinIO, with a key pair | The cloud's object storage, with the pod's own role |
| Document search | PostgreSQL (`pgvector`) | The cloud's search index, where one is set |
| In front | An nginx gateway that sends the API the paths the chart's Ingress would, and appends to `X-Forwarded-For`. Everyone arrives from the same address, so limits per address and the addresses in the audit log are shared | A load balancer, which sees each caller's |
| The worker | A namespace of its own, one folder shared through two claims | The same, on a shared file system |

Not tested here: anything a cloud's own install adds around the chart (its network, load balancer and firewall, roles, secret store, admission and network policies, and delivery from a repository), a metrics store for the War Room's Observer, and the loss of a machine.

## Files

| | |
|---|---|
| `values.yaml` | The chart's values |
| `cluster.yaml`, `namespaces.yaml` | The cluster and its namespaces |
| `stores.yaml`, `edge.yaml` | PostgreSQL, Redis and MinIO; the gateway and Keycloak |
| `sign-in/` | The look of Keycloak's sign-in page. An organisation's own provider shows its own |
| `war-room.yaml` | The module reader's role, and a demo app with a worker that always crashes |
| `module.py` | Signs in and switches the module on, from inside the API's pod |

Passwords, keys, the certificate and the kubeconfig are made on the first `up` and kept outside the repository, in `~/.local/state/automatos-kind-enterprise` (or `ENTERPRISE_STATE`), readable by you alone.
