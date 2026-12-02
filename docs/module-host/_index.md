# Module host

<details>
<summary>Relevant source files</summary>

- [orchestrator/services/module_host/manifest.py](../../orchestrator/services/module_host/manifest.py)
- [orchestrator/services/module_host/ids.py](../../orchestrator/services/module_host/ids.py)
- [orchestrator/services/module_host/signature.py](../../orchestrator/services/module_host/signature.py)
- [orchestrator/services/module_host/signer.py](../../orchestrator/services/module_host/signer.py)
- [orchestrator/services/module_host/packages.py](../../orchestrator/services/module_host/packages.py)
- [orchestrator/services/module_host/presence.py](../../orchestrator/services/module_host/presence.py)
- [orchestrator/services/module_host/entitlement.py](../../orchestrator/services/module_host/entitlement.py)
- [orchestrator/services/module_host/states.py](../../orchestrator/services/module_host/states.py)
- [orchestrator/services/module_host/rows.py](../../orchestrator/services/module_host/rows.py)
- [orchestrator/services/module_host/switching.py](../../orchestrator/services/module_host/switching.py)
- [orchestrator/services/module_host/module_keys.py](../../orchestrator/services/module_host/module_keys.py)
- [orchestrator/services/module_host/install_request.py](../../orchestrator/services/module_host/install_request.py)
- [orchestrator/core/auth/module_key_gate.py](../../orchestrator/core/auth/module_key_gate.py)
- [orchestrator/api/modules.py](../../orchestrator/api/modules.py)
- [orchestrator/api/module_packages.py](../../orchestrator/api/module_packages.py)
- [orchestrator/services/core_menu/entries.py](../../orchestrator/services/core_menu/entries.py)
- [orchestrator/api/menu.py](../../orchestrator/api/menu.py)
- [frontend/components/settings/modules/](../../frontend/components/settings/modules/)
- [frontend/lib/menu/](../../frontend/lib/menu/)

</details>

A **module** is something a workspace switches on and then sees in its menu. It has one id, one version and one manifest. The module host is the part of Automatos that reads manifests, keeps the list of modules an install knows, and answers one question: may this workspace use this module?

The requirement is [PRD-288](../PRDS/PRD-288-MODULES.md). This page describes what its first wave built.

## What works today, and what does not

| | |
|---|---|
| Works | An operator adds a module's package. Every workspace sees it under Settings → Modules, with its state. A workspace manager switches it on and off. A module that is on gets a section in the menu and a page of its own, and a server key if its manifest asks for one. |
| Not yet | Nothing reads inside a module's files. A module's agents, Playbooks and packs are stored and listed, not installed into the workspace. A module has no records and no pages beyond the host's own. Built-in code cannot be loaded. |

## Three states

A person sees a module only when all three hold, and their role holds one of the module's permission keys.

| State | Who decides | How |
|---|---|---|
| **Present** | The operator | The install holds every file the manifest lists, the operator has confirmed any service the module brings, and the module has no built-in part |
| **Allowed** | The contract | Open core allows a module made only of data parts. The hosted service answers from the workspace's plan |
| **On** | A workspace manager | Settings → Modules, for that workspace |

Settings → Modules shows one word for each module, and one action:

| Word | Action | What happens |
|---|---|---|
| Not allowed | Ask for it | Shows who to contact (`MODULES_CONTACT`). Nothing is sent |
| Not present | Request install | Files one board ticket for the operator, saying what is missing |
| Off | Switch on | Shows what the module's key may do, asks for a fresh sign-in check, then switches it on |
| On | Switch off | Removes its menu section and revokes its key. Deletes nothing |
| Read-only | None | Its pages can be read. Its key cannot write |

## The manifest

A manifest is `module.json`, on the Marketplace's bundle envelope with the type `module`.

```json
{
  "bundle": 1,
  "type": "module",
  "externalId": "5f0c2a9e7b414d6f8a3e1c0b9d2f4a67",
  "version": "0.1.0",
  "name": "Example",
  "description": "One sentence a person reads on the Modules screen.",
  "category": "operations",
  "icon": "box",
  "tags": [],
  "publisher": {"name": "Example Ltd"},
  "module": {
    "schema": "automatos-module/v1",
    "id": "example.orders",
    "needs": {"core": ">=0.14.0", "modules": [], "optional": []},
    "parts": [
      {"socket": "records", "form": "data", "files": [{"path": "records.json", "sha256": "<sha256 of the file's text>"}]}
    ],
    "permissions": ["example.orders:read", "example.orders:manage"],
    "scopes": ["tasks:write"]
  }
}
```

- **The id** is `<namespace>.<slug>`. The namespace is a lower-case letter, then up to 19 letters or digits. The slug is a lower-case letter, then up to 29 letters, digits or hyphens, and does not end in a hyphen.
- **Everything a module adds is named from its id.** Its page is `/m/<namespace>/<slug>`. Each permission key is `<id>:<name>`. A name outside the id is refused, and the refusal says which name.
- **A part** fills one socket and has one form: `data`, `service` or `built-in`. A data part lists its files, each with the sha256 of its text. A service part names its chart and its images.
- **`needs.modules`** are modules this one cannot work without. The install must know them before it takes this package, and each must be on in a workspace before this one is switched on there.
- **`needs.optional`** are modules a part may wait for. A part that names one in its own `needs` is left out while that module is absent, and the module's row says so.
- **`needs.core`** is `>=X.Y.Z`. A development build has no release version to compare: the package is accepted and its row says the version is unknown.
- **`scopes`** are what the module's server key may do. Only scopes a server key can already be given are accepted.

### Permission keys

A role holds a module's permission key by the key's name:

| Name | Held by |
|---|---|
| `read` | Viewer, editor, admin, owner |
| `write` | Editor, admin, owner |
| `manage`, and any other name | Admin, owner |

A module that lists no permission key is visible to no one.

### The signature

The `automatos` namespace takes only packages that carry a signature one of the install's trusted signing keys verifies. Any other namespace may be unsigned, and its row then says "Not reviewed". A signature that does not verify is always refused.

The signature travels beside the manifest:

```json
{"form": "automatos-module-signature/v1", "algorithm": "ed25519", "keyId": "ed25519:…", "signature": "<base64>"}
```

It is an Ed25519 signature over the canonical JSON of `{form, id, version, digest}`, where the digest is the sha256 of the manifest's canonical bytes. The digest covers every file, because the manifest lists each file's sha256.

A signing key that is revoked after a package was added stops counting. The module's row then says "Not reviewed", and a module in the `automatos` namespace is no longer present: it is hidden and its key is refused.

## Adding a module (the operator)

A package is the manifest and the text of the files it lists. A system admin adds it, after a fresh sign-in check:

```http
PUT /api/modules/example.orders/package

{
  "manifest": { … the module.json above … },
  "files": {"records.json": "{\"types\": []}"},
  "signature": null,
  "services_confirmed": false
}
```

- The answer is the module's row. A refusal is a 422 whose `detail` says what to change. Nothing is stored when a package is refused.
- **A manifest with no files** makes the module known and not present. Workspaces then see it and can ask for it.
- **`services_confirmed`** says the operator has installed the module's services. Automatos never changes the cluster itself.
- Sending a package again replaces the one the install holds.
- `DELETE /api/modules/example.orders/package` removes it. In every workspace the module is switched off and its key is revoked. Each workspace's own row for the module stays.
- A package may hold up to `MODULE_PACKAGE_MAX_BYTES` (2 MiB unless set).

## The module key

Switching a module on mints one server key for that module in that workspace, when its manifest lists scopes.

- It holds exactly the manifest's scopes. The person switching the module on sees them first, and the secret is shown once.
- It is refused when its module is not present, allowed and on in that workspace. While the module is read-only, it can read and cannot write.
- Each write it makes leaves an audit row that names the module. A board ticket it files is tagged `module:<id>`.
- Switching the module off revokes it. It cannot be revoked from the API keys screen.
- A minted key is never widened. After an upgrade changes the manifest's scopes, the key keeps the scopes it was minted with, and the module's row says to switch it off and on again. A key that holds a scope the manifest no longer lists is refused until then.

## Routes

| Route | Who |
|---|---|
| `GET /api/modules`, `GET /api/modules/{id}` | Any member |
| `POST /api/modules/{id}/on` | A workspace manager, after a fresh sign-in check |
| `POST /api/modules/{id}/off` | A workspace manager |
| `POST /api/modules/{id}/install-request` | A workspace manager |
| `PUT /api/modules/{id}/package`, `DELETE /api/modules/{id}/package` | A system admin, after a fresh sign-in check |
| `GET /api/menu` | Any member |

A server key reaches none of them.

## The menu

Core serves one menu at `GET /api/menu`: its own entries, then a section for each module the caller may see. Studio's sidebar, the classic rail, the classic phone menu and every theme (through `useCoreNav()`) draw it. See [Navigation & Layout](../frontend-architecture/navigation-layout.md).

The discovery document at `/.well-known/automatos.json` lists the capabilities `menu` and `modules`. It never says which modules an install has.

## Settings

| Setting | What it does |
|---|---|
| `MODULE_PACKAGE_MAX_BYTES` | The most a package may hold: its manifest and its files together |
| `MODULES_CONTACT` | The sentence shown under "Ask for it" |
