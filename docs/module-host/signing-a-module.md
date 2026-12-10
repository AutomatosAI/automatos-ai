# Signing a module

<details>
<summary>Relevant source files</summary>

- [.github/workflows/sign-module.yml](../../.github/workflows/sign-module.yml)
- [.github/workflows/sign-release.yml](../../.github/workflows/sign-release.yml)
- [orchestrator/scripts/sign_module.py](../../orchestrator/scripts/sign_module.py)
- [orchestrator/scripts/sign_release.py](../../orchestrator/scripts/sign_release.py)
- [orchestrator/scripts/release_request.py](../../orchestrator/scripts/release_request.py)
- [orchestrator/scripts/release_proof.py](../../orchestrator/scripts/release_proof.py)
- [orchestrator/scripts/release_registry.py](../../orchestrator/scripts/release_registry.py)
- [orchestrator/scripts/release_changes.py](../../orchestrator/scripts/release_changes.py)
- [orchestrator/scripts/release_summary.py](../../orchestrator/scripts/release_summary.py)
- [orchestrator/scripts/module_signer.py](../../orchestrator/scripts/module_signer.py)
- [orchestrator/scripts/module-signer-requirements.txt](../../orchestrator/scripts/module-signer-requirements.txt)
- [orchestrator/scripts/release-proof-requirements.txt](../../orchestrator/scripts/release-proof-requirements.txt)
- [orchestrator/services/module_host/signed_bytes.py](../../orchestrator/services/module_host/signed_bytes.py)
- [orchestrator/services/module_host/signature.py](../../orchestrator/services/module_host/signature.py)
- [orchestrator/services/themes/signature_verify.py](../../orchestrator/services/themes/signature_verify.py)
- [orchestrator/services/themes/data/signing-keys.json](../../orchestrator/services/themes/data/signing-keys.json)

</details>

A module in the `automatos` namespace is taken only with Automatos's signature ([The signature](_index.md#the-signature)). Two workflows make that signature, with the same key, and a person approves each run before the key is used:

- **Sign a release's modules** (`sign-release.yml`) is the usual path. A module release asks for it once its checks have passed, and it signs every module of the release in one run, after one approval. See [Signing a release's modules](#signing-a-releases-modules).
- **Sign a module** (`sign-module.yml`) is run by hand, for one module. It is for a one-off, and it is described first below.

## What the workflow does

It takes the module's manifest (the text of its `module.json`) and, optionally, `expect_digest`: the digest the manifest must have. It runs three jobs.

1. **Read the manifest** runs with no secrets and a read-only token. It reads the manifest with core's own check (`parse_manifest`) and refuses, with one sentence:
   - text that is not a module's manifest: a theme's `theme.json`, any other bundle, or anything that is not JSON;
   - a module outside the namespaces Automatos signs for (today only `automatos`);
   - a digest other than `expect_digest`, when it is given.

   Otherwise its summary shows:
   - who started the run;
   - the module's id, version and digest;
   - what the module asks for: its publisher, the modules it needs (hard and optional), its permission keys, its scopes, and every part with its files' paths and sha256;
   - the exact text the signature will sign.
2. **Sign the text** runs only from `main`, in the `module-signing` environment, so it waits for a required reviewer. The key is never in a job that installed or imported Automatos's own code:
   - the job checks out only the signer (`orchestrator/scripts/module_signer.py`) and its requirements file;
   - it installs only `cryptography` and what it needs, each pinned and hash-checked as in `requirements.lock`;
   - it runs the signer with `python -I`. The signer signs the first job's text only if it is canonical JSON of exactly `{form, id, version, digest}`, with the module signature's form, an `automatos` id and the digest the reviewer saw;
   - only the Sign step reads `MODULE_SIGNING_KEY`, and the key is never printed. The step's answer, `{keyId, signature}`, goes to the next job.
3. **Check the signature** runs with no secrets. It reads the manifest again and refuses it unless:
   - its digest is the one the reviewer saw;
   - its signed text is exactly the text that was signed;
   - core's own check verifies the signature against `orchestrator/services/themes/data/signing-keys.json`, by the key the answer names. A key that is not in that file, is not active, or is not marked to sign modules is refused.

   Only then does it upload the `module-signature` artifact and write it to the run's summary. When anything is refused, nothing is published.

**This repository is public.** A run's inputs, its summaries and its artifacts are public too. Dispatch only a manifest that is ready to publish.

The signed text is the canonical JSON of `{form, id, version, digest}`. The digest is the sha256 of the manifest's canonical bytes, and the manifest lists each file's sha256, so the signature covers every file.

## One-time setup

1. **Make the key** on your own machine. This needs OpenSSL 3; macOS's built-in LibreSSL may not make Ed25519 keys, so use Homebrew's `openssl@3` if it refuses.

   ```bash
   openssl genpkey -algorithm ed25519 -out module-signing.pem
   openssl pkey -in module-signing.pem -pubout -outform DER | base64
   printf 'ed25519:%s\n' "$(openssl pkey -in module-signing.pem -pubout -outform DER | shasum -a 256 | cut -c1-16)"
   ```

   The first command writes the private key as a PKCS#8 PEM. The second prints the public key (`spki`), and the third prints its key id (`keyId`).
2. **Create the `module-signing` environment.** Go to Settings › Environments › New environment, and name it `module-signing`.
   - **Required reviewers:** yourself. Leave "Prevent self-review" off if you both start and approve runs.
   - **Deployment branches and tags:** selected branches, `main` only.
3. **Store the private key** as the environment's only secret, then keep an offline backup and delete the file from your machine:

   ```bash
   gh secret set MODULE_SIGNING_KEY --env module-signing --repo AutomatosAI/automatos-ai < module-signing.pem
   ```

   The key never goes in a repository, a ticket or a chat.

   - [ ] `MODULE_SIGNING_KEY` exists **only** as a secret of the `module-signing` environment. There is no repository-level or organization-level secret of that name (Settings › Secrets and variables › Actions, and the organization's own page).
4. **Publish the public half** in a core pull request. Add an entry to `orchestrator/services/themes/data/signing-keys.json`, beside the theme key:

   ```json
   {"keyId": "ed25519:<16 hex>", "spki": "<base64>", "status": "active", "added": "<YYYY-MM-DD>", "signs": ["modules"]}
   ```

   - `orchestrator/tests/test_prd261_signature_verify.py` pins the shipped file's exact text, so update it in the same pull request.
   - The design kit keeps the same file as `keys/theme-signing.json`, and its `scripts/sign/verify.ts` accepts only `keyId`, `spki`, `status` and `added`. In the same step, the kit must accept `signs` and carry the new entry.
   - An install trusts the key only once it runs a core version with that entry.

## Running it

The workflow can be run only once it is on `main`.

1. Start it. In Actions › Sign a module › Run workflow, choose `main` and paste the manifest. Or, from a terminal:

   ```bash
   gh workflow run sign-module.yml --repo AutomatosAI/automatos-ai --ref main -F manifest=@module.json
   ```

   Add `-f expect_digest=<digest>` to have the first job refuse any other manifest.
2. Read the first job's summary before you approve:
   - who started the run;
   - the module's id and version;
   - what it asks for: its needs, permission keys, scopes and files;
   - the digest. Compare it with the digest in the reviewed enterprise release or pull request the manifest comes from. They must be equal.

   If all of it is what you meant to sign, approve the `module-signing` deployment. If not, reject it.
3. Download the result:

   ```bash
   gh run download <run id> --repo AutomatosAI/automatos-ai -n module-signature
   ```

## What it returns

The `module-signature` artifact holds two files.

- **`signature.json`** is the envelope core takes beside the manifest:

  ```json
  {"form": "automatos-module-signature/v1", "algorithm": "ed25519", "keyId": "ed25519:…", "signature": "<base64>"}
  ```

  It goes in the `signature` field when the package is added (`PUT /api/modules/{id}/package`, see [Adding a module](_index.md#adding-a-module-the-operator)).
- **`signed.json`** holds `{"id", "version", "digest"}`: what was signed.

A manifest changed after signing needs a new signature: its digest changes, and core refuses the old one. Only whitespace and key order do not count, because the digest is taken over the canonical bytes.

## Signing a release's modules

**This workflow has never run.** Nothing below has been seen working against GitHub, the registry or the key: it is what the workflow file and its scripts do, held by tests that run in CI.

### Who asks

A module release asks. The one repository allowed to ask and the one workflow in it are values in the workflow file (`RELEASE_REPOSITORY` and `RELEASE_WORKFLOW`); today they are `AutomatosAI/automatos-enterprise` and its `.github/workflows/module-release.yml`. The release runs its checks at its tag (`module-vX.Y.Z`), then starts **Sign a release's modules** on `main` with three inputs:

- **`request_id`**: 32 lower-case hex characters. The run is named `Sign a release's modules (<request_id>)`, so the release can find its run.
- **`request`**: JSON text of exactly this shape, with 1 to 20 modules:

  ```json
  {"form": "automatos-module-signing-request/v1", "id": "<the request_id>",
   "release": {"repository": "<owner>/<name>", "tag": "module-vX.Y.Z", "commit": "<40 lower-case hex>", "run": "<the run's id>"},
   "modules": [{"manifest": "<the text of one module.json>"}]}
  ```

- **`proof`**: a GitHub Actions OIDC token the release's own job asked for, with the audience `automatos-module-signing:` followed by the sha256 hex of the request text's UTF-8 bytes, exactly as sent. The token is bound to that exact text: a request changed by one byte needs a new token.

### What the proof shows, and what it does not

The first job checks the proof before it reads the request: it must be signed with RS256 by a key in GitHub's OIDC key set, issued by `https://token.actions.githubusercontent.com`, not expired, and its audience must be the value above. Then its claims must say the asker is the release it claims to be:

| Claim | Must be |
|---|---|
| `repository` | the allowed repository, and the request's `release.repository` |
| `ref` and `ref_type` | `refs/tags/<tag>` and `tag` |
| `sha` | the request's `release.commit` |
| `event_name` | `push` |
| `run_id` | the request's `release.run` |
| `workflow_ref` | `<repository>/<allowed workflow>@refs/tags/<tag>` |

So the proof shows that the request came from that repository's release workflow, at that tag and commit, in that run, and that it asked for exactly that text. **It does not show that the commit is on that repository's `main` branch, and it does not show what the release's checks did.** The release's checks run from the workflow file at that commit, so a commit that is not on `main` may have run other checks, or none. The approver stands for both: the summary links the commit, whose page on GitHub names the branches that hold it, and the approver checks that `main` is one of them and reads what changed.

The proof is a live token until it expires, and this repository's logs are public. A step's `env` is printed in the log, so the first job reads the proof from the run's event file and no `env` ever holds it.

A GitHub token lives for minutes, so the first job checks it with only PyJWT and cryptography installed (each pinned and hash-checked, `release-proof-requirements.txt` beside the signer's file), before it installs the orchestrator's locks.

### What the approver reads

The first job then reads every manifest with core's own check, as **Sign a module** does, and refuses the whole request, with one sentence, if any module is not a module's manifest, is outside the `automatos` namespace, is at another version than the tag's, or appears twice. For each module it then looks for the last version Automatos signed:

- It reads the module's package from the registry the release publishes to (`ghcr.io/automatosai/module-packages/<module id>`, the workflow's `PACKAGE_REGISTRY` and `PACKAGE_REPOSITORY_PREFIX`), choosing the highest plain version below the one asked for that the registry lists. It reads the registry's list of versions once, and not a second page of it: when a module has more versions than one page holds, the comparison may be with an older version, or with nothing.
- It trusts that package only when core's own check verifies its signature for the manifest it carries.
- When none can be read or trusted, the summary says so in one sentence and treats everything the module asks for as new. That never stops the run.

The summary, which the approver reads before approving the `module-signing` deployment, shows:

1. who asked: the repository, the tag, links to the commit and to the release's run, who started this run, the request's id, what the proof shows and does not show, and the check to make on the commit's page;
2. one table over all modules: id, version, digest, the earlier version it was compared with, and whether it **asks for more than before**;
3. for each module, **Asks for more than before**: new scopes, new permission keys, new parts, new or changed charts and images, and a changed publisher. Or the sentence that it asks for nothing new;
4. the rest of what changed: scopes, permission keys and parts removed, changed needs (core range, hard and optional modules), a changed name, and files added, removed and changed, by path. A changed file is named, not shown: for a module compared with an earlier version, the summary links what changed in the release's repository between the two releases' tags. The list ends with every place the manifest differs from the earlier one, whatever the field, because the signature covers the whole manifest;
5. collapsed: what the module asks for, the whole manifest, and the exact text the signature signs.

Everything that comes from the request or the registry is shown inside code spans or code blocks, so no Markdown or HTML in it is rendered. A page longer than GitHub shows for one step stops the run before anyone is asked to approve. If any of it is not what you meant to sign, reject the deployment: nothing is signed.

### What comes back

The second job signs every module's text or none, in one step, the only one that reads `MODULE_SIGNING_KEY`, with the same care as **Sign a module**: only the signer and its requirements file are checked out, only cryptography is installed, and the signer runs with `python -I`. It applies to each text the checks it applies to one, and refuses the whole batch if any fails. The third job checks every answer with core's own check and, only when every module passes, uploads the artifact **`module-signatures`**:

```text
<module id>/signature.json
<module id>/signed.json
```

for each module of the request. Each pair is byte for byte what **Sign a module** returns for that manifest (see [What it returns](#what-it-returns)). If any module fails the check, nothing is uploaded.

**This repository is public.** A run's inputs, its summaries and its artifacts are public too.
