# Signing a module

<details>
<summary>Relevant source files</summary>

- [.github/workflows/sign-module.yml](../../.github/workflows/sign-module.yml)
- [orchestrator/scripts/sign_module.py](../../orchestrator/scripts/sign_module.py)
- [orchestrator/scripts/module_signer.py](../../orchestrator/scripts/module_signer.py)
- [orchestrator/scripts/module-signer-requirements.txt](../../orchestrator/scripts/module-signer-requirements.txt)
- [orchestrator/services/module_host/signed_bytes.py](../../orchestrator/services/module_host/signed_bytes.py)
- [orchestrator/services/module_host/signature.py](../../orchestrator/services/module_host/signature.py)
- [orchestrator/services/themes/signature_verify.py](../../orchestrator/services/themes/signature_verify.py)
- [orchestrator/services/themes/data/signing-keys.json](../../orchestrator/services/themes/data/signing-keys.json)

</details>

A module in the `automatos` namespace is taken only with Automatos's signature ([The signature](_index.md#the-signature)). The **Sign a module** workflow makes that signature. It is run by hand, and a person approves each run before the key is used.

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
