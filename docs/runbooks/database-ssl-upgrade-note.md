# Upgrade Note: PostgreSQL Database Source SSL Enforcement (PRD-318 US-103)

Starting with this release, live PostgreSQL database queries (schema introspection, natural-language queries, and saved query templates) enforce the exact `ssl_mode` (or legacy `ssl`) and `allowUnauthorizedCerts` settings saved on the PostgreSQL credential—matching the Credential Store **Test** button.

## What can change on upgrade

Previously, live PostgreSQL queries ignored the credential's saved SSL mode and fell back to libpq's default `prefer` mode. After upgrading, PostgreSQL database sources that answered previously can stop working if their saved SSL mode does not match the server:

- **`require`** where the PostgreSQL server does not support SSL (refused: *"The server does not support SSL, and this sign-in requires it."*).
- **`verify-ca` / `verify-full`** (unless `allowUnauthorizedCerts` is enabled) where the server's certificate is self-signed, untrusted, or does not match the hostname (refused: *"The server's SSL certificate is not trusted or does not match the host name."*). Note that `verify-ca` also verifies the server hostname against trusted public CAs (PRD-318 D7).
- **`disable`** where the PostgreSQL server insists on SSL (`hostssl` in `pg_hba.conf`) (refused: *"The server requires SSL, and this sign-in has SSL disabled."*).

## Action before upgrading

Open **Settings → Credentials** and press **Test** on every PostgreSQL credential used by a Database Knowledge source before upgrading. Any credential that passes **Test** will continue to work for schema introspection, questions, and saved queries after the upgrade; adjust the saved SSL mode on any credential that fails **Test**.
