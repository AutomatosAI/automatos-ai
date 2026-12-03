# Signing a module

<details>
<summary>Relevant source files</summary>

- [.github/workflows/sign-module.yml](../../.github/workflows/sign-module.yml)
- [orchestrator/scripts/sign_module.py](../../orchestrator/scripts/sign_module.py)
- [orchestrator/services/module_host/signed_bytes.py](../../orchestrator/services/module_host/signed_bytes.py)
- [orchestrator/services/module_host/signature.py](../../orchestrator/services/module_host/signature.py)
- [orchestrator/services/themes/signature_verify.py](../../orchestrator/services/themes/signature_verify.py)
- [orchestrator/services/themes/data/signing-keys.json](../../orchestrator/services/themes/data/signing-keys.json)

</details>

A module in the `automatos` namespace is taken only with Automatos's signature ([The signature](_index.md#the-signature)). The **Sign a module** workflow makes that signature. It is run by hand, and a person approves each run before the key is used.

## What the workflow does

It takes one input: the module's manifest, the text of its `module.json`. It runs two jobs.

1. **Read the manifest** runs with no secrets and a read-only token. It reads the manifest with core's own check (`parse_manifest`) and refuses, with one sentence:
   - text that is not a module's manifest: a theme's `theme.json`, any other bundle, or anything that is not JSON;
   - a module outside the namespaces Automatos signs for (today only `automatos`).

   Otherwise it writes the module's id, its version, its digest and the exact text the signature will sign to the run's summary.
2. **Sign the manifest** runs only from `main`, in the `module-signing` environment, so it waits for a required reviewer. Once approved, it:
   - reads the manifest again and refuses it if its digest is not the one the first job showed;
   - signs it with the `MODULE_SIGNING_KEY` secret (only this step reads it, and it is never printed);
   - checks the signature with core's own check against `orchestrator/services/themes/data/signing-keys.json`. A key that is not in that file, is not active, or is not marked to sign modules fails the run, and nothing is written;
   - uploads the result as the `module-signature` artifact and writes it to the run's summary.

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

2. Read the first job's summary: the module's id, its version and the digest. If they are what you meant to sign, approve the `module-signing` deployment. If not, reject it.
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
