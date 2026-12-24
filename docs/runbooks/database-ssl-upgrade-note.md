# Upgrade Note: PostgreSQL Database Source SSL Enforcement (PRD-318 US-103)

Starting with this release, live PostgreSQL database queries (schema introspection, natural-language queries, and saved query templates) enforce the exact `ssl_mode` (or legacy `ssl`) and `allowUnauthorizedCerts` settings saved on the PostgreSQL credential—matching the Credential Store **Test** button.

## What can change on upgrade

Previously, live PostgreSQL queries ignored the credential's saved SSL mode and fell back to libpq's default `prefer` mode. After upgrading, PostgreSQL database sources that answered previously can stop working if their saved SSL mode does not match the server:

- **`require`** where the PostgreSQL server does not support SSL (refused: *"The server does not support SSL, and this sign-in requires it."*).
- **`verify-ca` / `verify-full`** (unless `allowUnauthorizedCerts` is enabled) where the server's certificate is self-signed, untrusted, or does not match the hostname (refused: *"The server's SSL certificate is not trusted or does not match the host name."*). Note that `verify-ca` also verifies the server hostname against trusted public CAs (PRD-318 D7).
- **`disable`** where the PostgreSQL server insists on SSL (`hostssl` in `pg_hba.conf`) (refused: *"The server requires SSL, and this sign-in has SSL disabled."*).

## Legacy SSL values whose behavior changes

- **Legacy boolean `ssl=True` / `"true"` / `"yes"` / `"on"` / `"1"`**: previously fell back to opportunistic SSL on **Test** (allowing plain connections to servers without SSL); this release normalizes them to **`require`**, so servers without SSL are refused.
- **Legacy boolean `ssl=False` / `"false"` / `"off"` / `"none"` / `"0"`**: normalized to **`disable`**; servers that enforce `hostssl` will refuse them.
- **Unsupported/typo `ssl_mode` strings** (anything outside `disable`, `allow`, `prefer`, `require`, `verify-ca`, `verify-full`, blanks, or legacy booleans): previously ignored and silently downgraded to `prefer`; this release rejects them on both save and read.

## Action before upgrading

Validate every PostgreSQL credential used by a Database Knowledge source against the **target release** (for example in a staging environment) before rolling out to production. A passing **Test** on an older release does **not** guarantee compatibility—especially for legacy `ssl=True` credentials or servers with untrusted certificates—because older releases used looser SSL handling. Open **Settings → Credentials** on the target release, run **Test** on each PostgreSQL credential, and update any saved `ssl_mode` or `allowUnauthorizedCerts` setting that fails.
