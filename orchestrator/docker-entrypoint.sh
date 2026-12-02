#!/bin/bash
# =============================================================================
# Automatos AI - Backend Entrypoint Script
# =============================================================================
# The only owner of migrations (PRD-176 F051, PRD-262 US-029). The boot steps:
#   1. Waits for PostgreSQL to be ready
#   2. Verifies the database connection
#   3. Initializes an empty database, then runs Alembic migrations (fail closed),
#      unless alembic_version already holds the code's head(s) (PRD-262 US-030)
#   4. Loads seed data (idempotent): before a server, the boot loader, and only
#      when seed_fingerprint.loader changed (PRD-262 US-031); `migrate`, the full one
#   5. Ensures the local-edition workspace and operator exist (local only)
# Steps 1-3 are the migration step; 4-5 run only where a flag below asks.
# When BUILT_IN_MODULES is set, each built-in module's own migration chain runs
# inside the migration step, after core's migrations
# (scripts/upgrade_built_in_chains.py); a failed chain stops the boot.
#
# The image carries this script as its ENTRYPOINT. How it runs:
#
#   docker-entrypoint.sh migrate
#       Runs all five steps, then exits 0 without starting the app. Idempotent.
#       It always runs the full seed loader, whatever the fingerprint. A failed
#       seed fails it (exit 1). This is what a Kubernetes migration Job runs
#       before app pods start. It ignores AUTOMATOS_SKIP_MIGRATIONS.
#
#   docker-entrypoint.sh <server command>   (the image CMD: uvicorn)
#       The boot steps run first, then the server. Each flag has one meaning:
#       AUTOMATOS_SKIP_MIGRATIONS=true: none of the boot steps run. The Helm
#         api pods set it, because the migration Job owns the schema there.
#       AUTOMATOS_MIGRATE_ON_BOOT=true: the migration step, then the boot seed
#         loader (when its fingerprint changed) and the local workspace and
#         operator; a failed seed only warns. Set by envs/api.defaults, so
#         `docker compose up` does this.
#       Neither set (Railway): the migration step only. The seed loader never
#         runs there: its package seed is a full refresh, which would
#         overwrite the packages curated in production.
#       The image CMD runs no alembic of its own: it execs uvicorn.
#
#   docker-entrypoint.sh <any other command>   (a one-off)
#       Runs the command as given, with no boot step: `docker compose run
#       backend <cmd>` and CI's `docker run <image> python -c …` neither
#       migrate nor seed. A server command starts uvicorn: directly, as
#       `python -m uvicorn`, or through `sh -c` (after an optional `exec`).
#
#   AUTOMATOS_LIVENESS_WATCHDOG=true (envs/api.defaults): the command runs as
#   this script's child, and a server that stops serving is stopped so the
#   container exits and restarts (the liveness watchdog, below).
#
#   WEB_CONCURRENCY=0 (envs/api.defaults; `auto` too): before a server starts,
#   the worker count is sized to the container's CPUs and memory and exported as
#   a number, which uvicorn reads (below). A number from 1 up passes through
#   unchanged, as the image's 4 does on Railway.
#
# Database connection: POSTGRES_HOST/PORT/USER/PASSWORD/DB when POSTGRES_HOST
# is set (compose); otherwise DATABASE_URL (Railway, Kubernetes secrets). Either way,
# pg_isready and psql get the password in PGPASSWORD for their one command, and no
# command line carries it.
# =============================================================================

set -e

# =============================================================================
# Database connection helpers
# =============================================================================
# pg_isready and psql against whichever connection the environment provides.
# The password reaches them in PGPASSWORD, set for the one command, never on the
# command line. The POSTGRES_* form: psql gets POSTGRES_PASSWORD there, and
# pg_isready, which only asks whether the server answers, gets none. The
# DATABASE_URL form: read_database_password takes the password out of the address
# once, and both tools get the address without it and the password, decoded, in
# PGPASSWORD. Nothing is exported for the whole script, so the command it finally
# execs is given no PGPASSWORD.
require_database_settings() {
    if [ -z "${POSTGRES_HOST:-}" ] && [ -z "${DATABASE_URL:-}" ]; then
        echo "❌ No database configured: set POSTGRES_HOST (with POSTGRES_PORT/USER/PASSWORD/DB) or DATABASE_URL"
        exit 1
    fi
    read_database_tls
    read_database_password
}

# PRD-278 W3: DATABASE_SSLMODE and DATABASE_SSLROOTCERT, the settings the app's own
# connections read, reach pg_isready and psql as libpq's PGSSLMODE and PGSSLROOTCERT.
# read_database_tls reads them once, the way the app does: trimmed, the mode lowercased,
# blank as unset. A mode libpq doesn't know, a CA file without verify-ca or verify-full,
# or verify-ca or verify-full without a CA file, stops the script before it waits for the
# database, with a line that names the settings and never the address or the file's path.
# The CA must be a file: the Python steps after this one check that it holds a certificate.
DB_TLS_SSLMODE=""
DB_TLS_SSLROOTCERT=""
# libpq uses GSSAPI encryption, where Kerberos credentials allow it, in preference to TLS
# whatever sslmode says, and then checks no certificate. With verify-ca or verify-full,
# PGGSSENCMODE turns it off, so the certificate check asked for is in force
# (core/database/tls.py). A gssencmode in a libpq service file is read before it.
DB_TLS_GSSENCMODE=""
NO_GSS_ENCRYPTION="disable"

trim() {
    local value="$1"
    value="${value#"${value%%[![:space:]]*}"}"
    printf '%s' "${value%"${value##*[![:space:]]}"}"
}

read_database_tls() {
    DB_TLS_GSSENCMODE=""
    DB_TLS_SSLMODE="$(trim "${DATABASE_SSLMODE:-}")"
    DB_TLS_SSLMODE="${DB_TLS_SSLMODE,,}"
    DB_TLS_SSLROOTCERT="$(trim "${DATABASE_SSLROOTCERT:-}")"
    case "$DB_TLS_SSLMODE" in
        ""|disable|allow|prefer|require|verify-ca|verify-full) ;;
        *)
            echo "❌ DATABASE_SSLMODE must be one of disable, allow, prefer, require, verify-ca, verify-full"
            exit 1
            ;;
    esac
    if [ -n "$DB_TLS_SSLROOTCERT" ]; then
        case "$DB_TLS_SSLMODE" in
            verify-ca|verify-full) ;;
            *)
                echo "❌ DATABASE_SSLROOTCERT is used only with DATABASE_SSLMODE verify-ca or verify-full"
                exit 1
                ;;
        esac
    else
        case "$DB_TLS_SSLMODE" in
            verify-ca|verify-full)
                echo "❌ DATABASE_SSLMODE verify-ca and verify-full need DATABASE_SSLROOTCERT: the path of a file holding the CA certificate(s) that signed the database server's certificate"
                exit 1
                ;;
        esac
    fi
    case "$DB_TLS_SSLMODE" in
        verify-ca|verify-full) DB_TLS_GSSENCMODE="$NO_GSS_ENCRYPTION" ;;
    esac
}

# The DATABASE_URL form's password, read the way libpq reads a URI (fe-connect.c,
# conninfo_uri_parse_options and conninfo_uri_parse_params): the user part ends at the
# first @ before any /, and the password follows its first :. A password query key, read
# after it, wins over it, an empty one included. Both are percent-decoded once. When the
# password libpq would use is set, the tools get the address without either
# (DB_URL_ADDRESS) and that password, decoded (DB_URL_PASSWORD). When it is empty, they
# get the address without the user part's password and with its query as given. An
# address with no password is passed as given. None of these variables is exported.
#
# Each of these stops the script before it waits for the database, with a line that
# names the setting, never the address or the password:
#   - a control character anywhere in DATABASE_URL, a line break or a tab among them;
#   - a DATABASE_URL that is not a URL (libpq's keyword form) and names a password: the
#     app reads DATABASE_URL only as a URL (SQLAlchemy's make_url wants scheme://);
#   - a query parameter name written with a percent-escape: libpq decodes a name before
#     it matches it, so the password key, and with DATABASE_SSLMODE set the TLS keys that
#     libpq_url drops, are read here by their plain names only. libpq matches names
#     case-sensitively and refuses one it does not know, so another letter case fails
#     to connect rather than counting;
#   - a password libpq could not decode: a % without two hex digits after it, %00, or a
#     raw @ left in the address after the user part (a raw @ or / in the password).
DB_URL_ADDRESS=""
DB_URL_PASSWORD=""
KEPT_QUERY=""
QUERY_PASSWORD=""
QUERY_HAS_PASSWORD=""
PERCENT='%'
BACKSLASH='\'
HEX_DIGIT='[0123456789ABCDEFabcdef]'
PASSWORD_KEY='password='
URL_CONTROL_CHARACTER="DATABASE_URL holds a control character, such as a line break or a tab: remove it"
URL_KEYWORD_FORM="DATABASE_URL names a password but is not a URL: write it as postgresql://user:password@host:port/database"
URL_ENCODED_QUERY_NAME="A query parameter name in DATABASE_URL is percent-encoded: write each name plainly, so the entrypoint finds the address's password and TLS keys by name"
URL_UNDECODABLE_PASSWORD="DATABASE_URL holds a password libpq cannot decode: write each reserved character, @ and / among them, as % and two hex digits, and no %00"

refuse_database_url() {
    echo "❌ $1"
    exit 1
}

# True when every % in $1 starts two hex digits and none is %00, as libpq requires
# (conninfo_uri_decode).
is_percent_encoded() {
    local rest="${1//"$PERCENT"$HEX_DIGIT$HEX_DIGIT/}"
    case "$rest" in *"$PERCENT"*) return 1 ;; esac
    case "$1" in *"$PERCENT"00*) return 1 ;; esac
}

# $1 decoded once, for a value is_percent_encoded accepts: each %XX becomes that byte.
# Backslashes are doubled first, so printf's %b reads only the \xXX escapes made here,
# and a trailing x, which the caller drops, keeps a trailing newline through $(...).
percent_decode() {
    local value="${1//"$BACKSLASH"/"$BACKSLASH$BACKSLASH"}"
    printf '%b' "${value//"$PERCENT"/"${BACKSLASH}x"}x"
}

# Sets KEPT_QUERY (the query $1 without its password keys, joined by &), QUERY_PASSWORD
# (the last one's value) and QUERY_HAS_PASSWORD. Stops the script on a percent-encoded
# name or a password value libpq could not decode.
split_query_password() {
    local param params=() kept=()
    KEPT_QUERY="" QUERY_PASSWORD="" QUERY_HAS_PASSWORD=""
    [ -z "$1" ] || IFS='&' read -r -a params <<<"$1"
    for param in "${params[@]}"; do
        case "${param%%=*}" in *"$PERCENT"*) refuse_database_url "$URL_ENCODED_QUERY_NAME" ;; esac
        case "$param" in
            "$PASSWORD_KEY"*)
                QUERY_PASSWORD="${param#"$PASSWORD_KEY"}"
                QUERY_HAS_PASSWORD=1
                is_percent_encoded "$QUERY_PASSWORD" || refuse_database_url "$URL_UNDECODABLE_PASSWORD"
                ;;
            *) kept+=("$param") ;;
        esac
    done
    KEPT_QUERY="$(IFS='&'; printf '%s' "${kept[*]}")"
}

read_database_password() {
    DB_URL_ADDRESS="${DATABASE_URL:-}" DB_URL_PASSWORD=""
    [ -z "${POSTGRES_HOST:-}" ] || return 0
    case "$DB_URL_ADDRESS" in *[[:cntrl:]]*) refuse_database_url "$URL_CONTROL_CHARACTER" ;; esac
    case "$DB_URL_ADDRESS" in
        *://*) ;;
        *password*) refuse_database_url "$URL_KEYWORD_FORM" ;;
        *) return 0 ;;
    esac
    local scheme="${DB_URL_ADDRESS%%://*}://" rest="${DB_URL_ADDRESS#*://}"
    local userinfo="" user="" user_password="" password="" query=""
    case "${rest%%/*}" in
        *@*)
            userinfo="${rest%%@*}"
            rest="${rest#*@}"
            user="${userinfo%%:*}@"
            ;;
    esac
    case "$userinfo" in *:*) user_password="${userinfo#*:}" ;; esac
    case "${rest%%\?*}" in *@*) refuse_database_url "$URL_UNDECODABLE_PASSWORD" ;; esac
    is_percent_encoded "$user_password" || refuse_database_url "$URL_UNDECODABLE_PASSWORD"
    case "$rest" in *\?*) query="${rest#*\?}" ;; esac
    split_query_password "$query"
    password="$user_password"
    [ -z "$QUERY_HAS_PASSWORD" ] || password="$QUERY_PASSWORD"
    if [ -z "$password" ]; then
        [ -z "$user_password" ] || DB_URL_ADDRESS="${scheme}${user}${rest}"
        return 0
    fi
    DB_URL_ADDRESS="${scheme}${user}${rest%%\?*}${KEPT_QUERY:+?$KEPT_QUERY}"
    DB_URL_PASSWORD="$(percent_decode "$password")"
    DB_URL_PASSWORD="${DB_URL_PASSWORD%x}"
}

# libpq tools accept postgresql:// or postgres:// only. Drop a SQLAlchemy driver
# suffix (postgresql+psycopg2://, postgresql+asyncpg://), which the app accepts
# but pg_isready and psql reject. With DATABASE_SSLMODE set, the address's own keys that
# libpq turns into sslmode or sslrootcert are dropped too: sslmode, sslrootcert, and
# requiressl and ssl, which libpq translates to sslmode, and gssencmode when PGGSSENCMODE is
# set. libpq prefers the connection string to PGSSLMODE, PGSSLROOTCERT and PGGSSENCMODE, and
# the settings win here as they do in the app. Neither set: the address is passed as given.
# It is DB_URL_ADDRESS, without its password.
libpq_url() {
    local url keys="sslmode|sslrootcert|requiressl|ssl"
    url="$(printf '%s' "$DB_URL_ADDRESS" | sed -E 's#^(postgres(ql)?)\+[A-Za-z0-9_]+://#\1://#')"
    [ -z "$DB_TLS_GSSENCMODE" ] || keys="$keys|gssencmode"
    if [ -n "$DB_TLS_SSLMODE" ]; then
        url="$(printf '%s' "$url" | sed -E -e ':strip' -e "s/([?&])($keys)=[^&]*(&|\$)/\1/" -e 't strip' -e 's/[?&]$//')"
    fi
    printf '%s' "$url"
}

# The settings are exported in a subshell around the one command, never for this whole
# script: the server it execs would pass them to every libpq connection, a user's own
# database included. Neither set: neither is exported, and libpq behaves as before.
# The DATABASE_URL form's password goes the same way, as PGPASSWORD, when the address had
# one (DB_URL_PASSWORD); otherwise PGPASSWORD is left as the script was given it.
with_database_tls() {
    (
        if [ -n "$DB_TLS_SSLMODE" ]; then
            export PGSSLMODE="$DB_TLS_SSLMODE"
        fi
        if [ -n "$DB_TLS_SSLROOTCERT" ]; then
            export PGSSLROOTCERT="$DB_TLS_SSLROOTCERT"
        fi
        if [ -n "$DB_TLS_GSSENCMODE" ]; then
            export PGGSSENCMODE="$DB_TLS_GSSENCMODE"
        fi
        if [ -n "$DB_URL_PASSWORD" ]; then
            export PGPASSWORD="$DB_URL_PASSWORD"
        fi
        "$@"
    )
}

pg_ready() {
    if [ -n "${POSTGRES_HOST:-}" ]; then
        with_database_tls pg_isready -h "$POSTGRES_HOST" -p "${POSTGRES_PORT:-5432}" -U "$POSTGRES_USER"
    else
        with_database_tls pg_isready -d "$(libpq_url)"
    fi
}

db_psql() {
    if [ -n "${POSTGRES_HOST:-}" ]; then
        PGPASSWORD="${POSTGRES_PASSWORD:-}" with_database_tls psql -h "$POSTGRES_HOST" -p "${POSTGRES_PORT:-5432}" -U "$POSTGRES_USER" -d "$POSTGRES_DB" "$@"
    else
        with_database_tls psql "$(libpq_url)" "$@"
    fi
}

# =============================================================================
# Function: Wait for PostgreSQL
# =============================================================================
wait_for_postgres() {
    echo "⏳ Waiting for PostgreSQL to be ready..."

    max_attempts=30
    attempt=0

    until pg_ready > /dev/null 2>&1; do
        attempt=$((attempt + 1))
        if [ $attempt -ge $max_attempts ]; then
            echo "❌ PostgreSQL did not become ready in time"
            exit 1
        fi
        echo "   Attempt $attempt/$max_attempts - waiting..."
        sleep 2
    done

    echo "✅ PostgreSQL is ready!"
}

# =============================================================================
# Function: Check Database Connection
# =============================================================================
check_database() {
    echo ""
    echo "🔍 Verifying database connection..."

    if db_psql -c "\dt" > /dev/null 2>&1; then
        TABLE_COUNT=$(db_psql -t -c "SELECT COUNT(*) FROM information_schema.tables WHERE table_schema = 'public';" | tr -d ' ')
        echo "✅ Database connected! ($TABLE_COUNT tables found)"
    else
        echo "❌ Database connection failed"
        exit 1
    fi
}

# =============================================================================
# Function: Initialize an empty database
# =============================================================================
# Fresh (empty) database? Build the CI-proven schema and stamp at heads
# (PRD-209: replaces the stale init_complete_schema.sql snapshot — see
# scripts/init_fresh_db.py for why the migration forest cannot replay from
# empty). Fails CLOSED: a half-initialized database must never serve. Existing
# databases (alembic_version present) skip straight to incremental migrations,
# and init_fresh_db itself refuses a database that already has tables. A build
# that was interrupted leaves alembic_version behind WITH its incomplete-build
# marker (scripts/generate_schema_baseline.py); that database is not "existing",
# so it goes back to init_fresh_db, which finishes the build.
init_fresh_if_empty() {
    DB_STATE=$(db_psql -tc "SELECT CASE WHEN to_regclass('automatos_fresh_init_incomplete') IS NOT NULL THEN 'interrupted' WHEN to_regclass('alembic_version') IS NULL THEN 'empty' ELSE 'existing' END;" 2>/dev/null | tr -d ' ')
    if [ "$DB_STATE" = "existing" ]; then
        return 0
    fi
    echo ""
    if [ "$DB_STATE" = "interrupted" ]; then
        echo "♻️  A previous fresh-database initialization was interrupted — resuming it..."
    else
        echo "🆕 No alembic_version — initializing fresh database (CI-proven schema + stamp)..."
    fi
    if python -m scripts.init_fresh_db; then
        echo "✅ Fresh database initialized"
    else
        echo "❌ Fresh-database initialization failed — refusing to start"
        exit 1
    fi
}

# =============================================================================
# Function: Is the schema already at head? (PRD-262 US-030)
# =============================================================================
# alembic's own start imports the app's models (alembic/env.py) before it finds
# nothing to do: 7-9 s on a warm local boot, 35 s under load (F228).
# scripts/alembic_heads.py reads the code's head(s) from the migration scripts
# with no import (an AST parse) and compares them with alembic_version. True
# only when they are the same set. Everything else goes to alembic as before:
# an empty or unreadable alembic_version, a database behind the code, one ahead
# of it (a rollback, which alembic refuses loudly), or a migration script the
# AST reader cannot read.
ALEMBIC_HEADS_SCRIPT=scripts/alembic_heads.py

schema_at_head() {
    local stamped
    stamped=$(db_psql -tAc "SELECT version_num FROM alembic_version" 2>/dev/null) || return 1
    printf '%s\n' "$stamped" | python "$ALEMBIC_HEADS_SCRIPT"
}

# =============================================================================
# Function: Run Database Migrations (PRD-176 F051)
# =============================================================================
# Brings the schema to head via Alembic — the single owner of the schema
# lifecycle, run at most once per boot (the image CMD runs no alembic), and not
# at all when the schema is already at head (above). Fails CLOSED: unlike seed
# loading, a failed migration exits non-zero so the app never starts against a
# half-built schema.
run_migrations() {
    echo ""
    if schema_at_head; then
        echo "⏭️  schema at head — alembic skipped"
        return 0
    fi
    echo "🗄️  Running database migrations (alembic upgrade heads)..."

    if alembic upgrade heads; then
        echo "✅ Migrations applied (schema at head)"
    else
        echo "❌ Migration failed — aborting startup (will not run on a half-built schema)"
        exit 1
    fi
}

# PRD-288 §10.5 (D30): each built-in module's own migration chain, after core's, only when
# BUILT_IN_MODULES names one. Fails CLOSED, as a core migration does.
run_built_in_chains() {
    if ! python -m scripts.upgrade_built_in_chains; then
        echo "❌ A built-in module's migration chain failed — aborting startup"
        exit 1
    fi
}

# =============================================================================
# Function: Have the boot seeds' inputs changed? (PRD-262 US-031)
# =============================================================================
# The boot loader is a Python process that imports most of the seeders, about 38 s on a
# warm local boot, to redo seeds that could not have changed. It stores the fingerprint
# of its inputs (the seed files, the modules they import, the config values they read)
# in system_settings once every section ran clean. core/seeds/fingerprint.py computes
# the current one, importing config but not the app, and compares it with the stored
# one on stdin. True only when they match, and it then logs `seeds unchanged
# (fingerprint …) — skipped`. Anything else runs the loader as before: no stored value,
# an unreadable one, or a check that fails.
SEED_FINGERPRINT_CHECK=core.seeds.fingerprint
SEED_FINGERPRINT_SQL="SELECT value FROM system_settings WHERE category = 'boot' AND key = 'seed_fingerprint.loader' ORDER BY id DESC LIMIT 1"

boot_seeds_unchanged() {
    local stored
    stored=$(db_psql -tAc "$SEED_FINGERPRINT_SQL" 2>/dev/null) || return 1
    printf '%s\n' "$stored" | python -m "$SEED_FINGERPRINT_CHECK" loader
}

# =============================================================================
# Function: Load Seed Data
# =============================================================================
# Before a server (LIFECYCLE_MODE=boot), the boot loader (--boot) runs only when its
# fingerprint changed. It leaves out what the lifespan's boot leader seeds on every
# boot that runs its own stage: credential types, system settings, the create-only
# packages and the local first-run content (core/seeds/leader_stage.py). `migrate`
# runs the full loader every time, the full package refresh included.
load_seed_data() {
    echo ""
    echo "📦 Checking seed data..."

    local loader_args=()
    if [ "${LIFECYCLE_MODE:-boot}" = "boot" ]; then
        if boot_seeds_unchanged; then
            return 0
        fi
        loader_args=(--boot)
    fi

    # No shell-level "already loaded" gate on the rows: every section of the
    # loader is idempotent on its own (credential types insert-if-missing,
    # models/skills/personas/categories upsert, marketplace catalog checks by
    # name/slug). The old credential_types>0 early-return silently skipped every
    # LATER section (marketplace catalog, packages) on any pre-seeded database.
    echo "📥 Loading seed data (idempotent)..."

    # Run seed data loader AS A MODULE — script-mode sets sys.path[0] to the
    # script's own dir, so its `from config import config` (line 23) can never
    # resolve. (The old `database/` path also never existed in the image, so
    # this step silently failed on every boot since PRD-176; fail-open hid
    # both bugs. PRD-209 local-run finding.)
    if python -m core.database.load_seed_data "${loader_args[@]}"; then
        echo "✅ Seed data loaded successfully!"
    elif [ "${LIFECYCLE_MODE:-boot}" = "migrate" ]; then
        # A migration Job that reports success on an unseeded database hides
        # the failure until the first request; fail it instead.
        echo "❌ Seed data loading failed — migrate must not report success on an unseeded database"
        exit 1
    else
        echo "⚠️  Warning: Seed data loading failed (will continue anyway)"
    fi
}

# =============================================================================
# Function: Ensure the local-edition workspace exists (PRD-209)
# =============================================================================
# In local mode every anonymous request resolves to DEFAULT_WORKSPACE_ID; a
# boot that "succeeds" without that row is a shell that 500s on first use.
# Same idempotent shape as the CI seed (scripts/init_test_db.py). FAILS CLOSED
# in local mode — SaaS never enters this branch (AUTH_EDITION defaults saas).
ensure_local_workspace() {
    if [ "${AUTH_EDITION:-saas}" != "local" ] || [ -z "${DEFAULT_WORKSPACE_ID:-}" ]; then
        return 0
    fi
    echo ""
    echo "🏠 Ensuring local workspace ${DEFAULT_WORKSPACE_ID} exists..."
    # A brand-new install starts Auto-led onboarding: the row carries an explicit
    # not_started document (PRD-222's veteran backfill matches only stage-less rows
    # older than PRD-222 — see prd222_veteran_skip_backfill).
    # Values reach SQL as psql variables (:'name' quotes them), never by pasting
    # them into the statement. psql only interpolates variables in SQL it reads
    # itself, not in -c, so the statements come in on stdin.
    if db_psql -v ON_ERROR_STOP=1 -v workspace_id="$DEFAULT_WORKSPACE_ID" <<'SQL'
INSERT INTO workspaces (id, name, slug, is_personal, is_active, onboarding) VALUES (:'workspace_id', 'Local Workspace', 'local', TRUE, TRUE, '{"stage": "not_started", "stages": {}, "segment": {}}'::jsonb) ON CONFLICT (id) DO NOTHING;
SQL
    then
        echo "✅ Local workspace present"
    else
        echo "❌ Could not create the local workspace — refusing to start a shell instance"
        exit 1
    fi
    # The single local operator (users id 1 — api/chat.py's own fallback).
    # Idempotent; PRD-233 S6 makes name/email editable in Settings → Profile.
    if db_psql -v ON_ERROR_STOP=1 -v operator_email="${LOCAL_OPERATOR_EMAIL:-local@automatos.local}" >/dev/null <<'SQL'
INSERT INTO users (id, username, email, name, is_active) VALUES (1, 'local', :'operator_email', 'Local Operator', TRUE) ON CONFLICT (id) DO NOTHING;
SELECT setval(pg_get_serial_sequence('users','id'), GREATEST((SELECT max(id) FROM users), 1));
SQL
    then
        echo "✅ Local operator user present"
    else
        echo "❌ Could not seed the local operator user — refusing to start a shell instance"
        exit 1
    fi
}

# =============================================================================
# The boot steps, in order: wait -> check -> init -> migrate -> seed -> local
# =============================================================================
# The migration step: wait -> check -> init -> migrate.
run_migration_step() {
    echo "========================================="
    echo "Automatos AI Backend Starting..."
    echo "========================================="

    require_database_settings
    wait_for_postgres
    check_database
    init_fresh_if_empty
    run_migrations
    [ -z "${BUILT_IN_MODULES:-}" ] || run_built_in_chains
}

# The full lifecycle: the migration step, then the seeds and the local edition's
# workspace and operator (`migrate`, and AUTOMATOS_MIGRATE_ON_BOOT=true). The local
# workspace and operator are ensured whether or not the seed loader ran.
run_lifecycle() {
    run_migration_step
    load_seed_data
    ensure_local_workspace
}

# =============================================================================
# A server command, or a one-off (PRD-262 US-029)
# =============================================================================
# The boot steps run before the server only. A server command starts uvicorn:
# `uvicorn …`, `python -m uvicorn …`, or `sh -c '[exec] uvicorn …'` (the image
# CMD is shell form, which Docker runs as `/bin/sh -c '<CMD>'`).
SERVER_PROGRAM=uvicorn

# Prints the program a command starts. Call it in a subshell, $(…): it splits a
# `sh -c` script into words, with globbing off, to read its first one.
command_program() {
    case "${1##*/}" in
        sh|bash|dash)
            if [ "${2:-}" = "-c" ]; then
                set -f
                # shellcheck disable=SC2086  # the script's words, split on purpose
                set -- ${3:-}
                if [ "${1:-}" = "exec" ]; then
                    shift
                fi
                command_program "$@"
                return
            fi
            ;;
        python|python3|python3.*)
            if [ "${2:-}" = "-m" ]; then
                printf '%s' "${3:-}"
                return
            fi
            ;;
    esac
    printf '%s' "${1##*/}"
}

is_server_command() {
    [ "$(command_program "$@")" = "$SERVER_PROGRAM" ]
}

# Before a server command. AUTOMATOS_SKIP_MIGRATIONS=true: nothing.
# AUTOMATOS_MIGRATE_ON_BOOT=true: the full lifecycle. Neither: the migration
# step only, so Railway migrates and never runs the seed loader.
run_boot_steps() {
    if [ "${AUTOMATOS_SKIP_MIGRATIONS:-}" = "true" ]; then
        return 0
    fi
    if [ "${AUTOMATOS_MIGRATE_ON_BOOT:-}" = "true" ]; then
        run_lifecycle
    else
        run_migration_step
    fi
    echo ""
    echo "========================================="
    echo "🚀 Starting Backend Application"
    echo "========================================="
    echo "   API: http://0.0.0.0:${PORT:-8000}"
    echo "   Docs: http://0.0.0.0:${PORT:-8000}/docs"
    echo "   Environment: ${ENVIRONMENT:-}"
    echo "========================================="
    echo ""
}

# =============================================================================
# The worker count: WEB_CONCURRENCY=0, sized to this machine
# =============================================================================
# uvicorn reads WEB_CONCURRENCY when the command names no --workers. One worker is
# one event loop, so a call that blocks it stalls every request; a machine with
# room for more should run more. envs/api.defaults sets 0 for the local edition
# ("size it here"; `auto` means the same), which this resolves before the server
# starts: one worker per CPU and per WEB_CONCURRENCY_BYTES_PER_WORKER of memory
# the container may use, at most WEB_CONCURRENCY_MAX, at least 1. The container's own limits count, not the
# host's: the cgroup's CPU quota and memory limit (v2's cpu.max and memory.max,
# else v1's), so Docker Desktop's VM and a compose `cpus:`/`mem_limit:` are
# respected; without them nproc and /proc/meminfo's MemTotal. A number from 1 up
# (the image's 4, which Railway runs, or an operator's own in envs/api.local)
# passes through unchanged. Under --reload (the development stage) uvicorn runs one
# process whatever the count, so 0 resolves to 1 there. The count is logged once,
# as `uvicorn workers: N`, which the fresh-clone smoke reads. 0, not a word, is the
# default because uvicorn int()s WEB_CONCURRENCY: an image older than this
# resolver, run from a newer checkout, reads 0 as one process, where `auto` stops
# it with a ValueError.
# AUTOMATOS_CGROUP_DIR and AUTOMATOS_MEMINFO_FILE move the two places it reads,
# for the tests.
WEB_CONCURRENCY_SIZED="0 auto"  # the values sized to the machine
WEB_CONCURRENCY_MAX=4
WEB_CONCURRENCY_BYTES_PER_WORKER=4000000000
BYTES_PER_GB=1000000000
CGROUP_DIR="${AUTOMATOS_CGROUP_DIR:-/sys/fs/cgroup}"
MEMINFO_FILE="${AUTOMATOS_MEMINFO_FILE:-/proc/meminfo}"

is_count() {
    case "${1:-}" in
        ''|*[!0-9]*) return 1 ;;
    esac
}

# The first word of a file, or nothing when it cannot be read.
first_word() {
    local word="" _rest
    if [ -r "$1" ]; then
        read -r word _rest < "$1" || true
    fi
    printf '%s' "$word"
}

# The CPUs this container may use: nproc's count, or the cgroup's CPU quota
# (rounded down) when that is lower. "max" (no quota) and v1's -1 are not counts.
container_cpus() {
    local cpus quota="" period=""
    cpus=$(nproc 2>/dev/null) || cpus=1
    if [ -r "$CGROUP_DIR/cpu.max" ]; then
        read -r quota period < "$CGROUP_DIR/cpu.max" || true
    else
        quota=$(first_word "$CGROUP_DIR/cpu/cpu.cfs_quota_us")
        period=$(first_word "$CGROUP_DIR/cpu/cpu.cfs_period_us")
    fi
    if is_count "$quota" && is_count "$period" && [ "$period" -gt 0 ] && [ $((quota / period)) -lt "$cpus" ]; then
        cpus=$((quota / period))
    fi
    printf '%s' "$cpus"
}

# /proc/meminfo's MemTotal in bytes, or nothing when it cannot be read.
meminfo_total_bytes() {
    local key value _unit
    [ -r "$MEMINFO_FILE" ] || return 0
    while read -r key value _unit; do
        if [ "$key" = "MemTotal:" ] && is_count "$value"; then
            printf '%s' "$((value * 1024))"
            return 0
        fi
    done < "$MEMINFO_FILE"
}

# The memory this container may use, in bytes: MemTotal, or the cgroup's memory
# limit when that is lower. "max" (no limit) is not a count; v1's "no limit" is a
# number larger than MemTotal.
container_memory_bytes() {
    local total limit
    total=$(meminfo_total_bytes)
    limit=$(first_word "$CGROUP_DIR/memory.max")
    if [ -z "$limit" ]; then
        limit=$(first_word "$CGROUP_DIR/memory/memory.limit_in_bytes")
    fi
    if is_count "$limit" && { ! is_count "$total" || [ "$limit" -lt "$total" ]; }; then
        total=$limit
    fi
    printf '%s' "$total"
}

# $1 = CPUs, $2 = memory in bytes (empty when unknown, which allows one worker).
workers_for() {
    local count=$WEB_CONCURRENCY_MAX by_memory=1
    if is_count "$2"; then
        by_memory=$(($2 / WEB_CONCURRENCY_BYTES_PER_WORKER))
    fi
    if is_count "$1" && [ "$1" -lt "$count" ]; then
        count=$1
    fi
    if [ "$by_memory" -lt "$count" ]; then
        count=$by_memory
    fi
    if [ "$count" -lt 1 ]; then
        count=1
    fi
    printf '%s' "$count"
}

runs_reload() {
    case " $* " in
        *" --reload "*) return 0 ;;
    esac
    return 1
}

is_sized_here() {
    case " $WEB_CONCURRENCY_SIZED " in
        *" ${1:-unset} "*) return 0 ;;
    esac
    return 1
}

# Before a server command: WEB_CONCURRENCY=0 (or auto) becomes a number, and the
# count is logged. Anything else passes through as it is.
resolve_web_concurrency() {
    local asked="${WEB_CONCURRENCY:-}" cpus memory memory_said
    if ! is_sized_here "$asked"; then
        if [ -n "$asked" ]; then
            echo "👷 uvicorn workers: ${asked} (WEB_CONCURRENCY)"
        fi
        return 0
    fi
    if runs_reload "$@"; then
        export WEB_CONCURRENCY=1
        echo "👷 uvicorn workers: 1 (WEB_CONCURRENCY=${asked}; --reload runs one process)"
        return 0
    fi
    cpus=$(container_cpus)
    memory=$(container_memory_bytes)
    memory_said="memory unknown"
    if is_count "$memory"; then
        memory_said="$((memory / BYTES_PER_GB)) GB of memory"
    fi
    WEB_CONCURRENCY=$(workers_for "$cpus" "$memory")
    export WEB_CONCURRENCY
    echo "👷 uvicorn workers: ${WEB_CONCURRENCY} (WEB_CONCURRENCY=${asked}, sized here: ${cpus} CPUs, ${memory_said}; one per CPU and per $((WEB_CONCURRENCY_BYTES_PER_WORKER / BYTES_PER_GB)) GB, at most ${WEB_CONCURRENCY_MAX})"
}

# =============================================================================
# Liveness watchdog (F416)
# =============================================================================
# uvicorn's --reload supervisor (and its --workers one before 0.30) outlives a worker
# the kernel kills: the container stays "running" and unhealthy with nothing
# serving, and Docker's restart policy never applies to an unhealthy container
# (night 14: ~5 h dark after an OOM kill). With AUTOMATOS_LIVENESS_WATCHDOG=true
# the entrypoint runs the command as its child and probes it with the
# healthcheck script (docker-healthcheck.sh) every AUTOMATOS_LIVENESS_INTERVAL
# seconds. Once the server has served, AUTOMATOS_LIVENESS_RETRIES failed probes
# in a row stop it (TERM, then KILL after AUTOMATOS_LIVENESS_GRACE seconds) and
# the entrypoint exits non-zero, so the container exits and its restart policy
# brings it back. A server that exits by itself passes its exit status on. The
# watchdog arms at the first passing probe, so a slow boot (F228) is Docker's
# start_period to judge, never a restart. Off by default (the command is
# exec'd as before, as Railway runs it); envs/api.defaults turns it on.
LIVENESS_DEFAULT_INTERVAL_SECONDS=30
LIVENESS_DEFAULT_RETRIES=3
LIVENESS_DEFAULT_GRACE_SECONDS=10
LIVENESS_STOP_POLL_SECONDS=1
LIVENESS_EXIT_CODE=1

probe_server() {
    "${AUTOMATOS_HEALTHCHECK_CMD:-docker-healthcheck.sh}" > /dev/null 2>&1
}

# TERM the server, then KILL it if it is still there after the grace period.
stop_server() {
    grace=${AUTOMATOS_LIVENESS_GRACE:-$LIVENESS_DEFAULT_GRACE_SECONDS}
    kill -TERM "$SERVER_PID" 2>/dev/null || return 0
    waited=0
    while kill -0 "$SERVER_PID" 2>/dev/null; do
        if [ "$waited" -ge "$grace" ]; then
            kill -KILL "$SERVER_PID" 2>/dev/null || true
            return 0
        fi
        sleep "$LIVENESS_STOP_POLL_SECONDS"
        waited=$((waited + LIVENESS_STOP_POLL_SECONDS))
    done
}

watch_liveness() {
    interval=${AUTOMATOS_LIVENESS_INTERVAL:-$LIVENESS_DEFAULT_INTERVAL_SECONDS}
    retries=${AUTOMATOS_LIVENESS_RETRIES:-$LIVENESS_DEFAULT_RETRIES}
    armed=false
    failures=0
    while kill -0 "$SERVER_PID" 2>/dev/null; do
        sleep "$interval"
        if probe_server; then
            [ "$armed" = true ] || echo "🩺 Liveness watchdog armed (the backend serves)"
            armed=true
            failures=0
        elif [ "$armed" = true ]; then
            failures=$((failures + 1))
            echo "⚠️  Liveness probe failed ($failures/$retries)"
            if [ "$failures" -ge "$retries" ]; then
                echo "❌ The backend stopped serving — stopping it so the container exits and restarts"
                : > "$LIVENESS_MARK" || true
                stop_server
                return 0
            fi
        fi
    done
}

# Wait for the server's own exit status. A forwarded signal interrupts `wait`
# (status > 128) while the server is still stopping: wait again.
wait_for_server() {
    while :; do
        wait "$SERVER_PID" && return 0
        status=$?
        if [ "$status" -le 128 ] || ! kill -0 "$SERVER_PID" 2>/dev/null; then
            return "$status"
        fi
    done
}

run_supervised() {
    LIVENESS_MARK="${TMPDIR:-/tmp}/automatos-liveness.$$"
    rm -f "$LIVENESS_MARK"
    "$@" &
    SERVER_PID=$!
    trap 'kill -TERM "$SERVER_PID" 2>/dev/null || true' TERM INT
    watch_liveness &
    WATCHDOG_PID=$!
    server_status=0
    wait_for_server || server_status=$?
    kill "$WATCHDOG_PID" 2>/dev/null || true
    if [ -e "$LIVENESS_MARK" ]; then
        rm -f "$LIVENESS_MARK"
        exit "$LIVENESS_EXIT_CODE"
    fi
    exit "$server_status"
}

# =============================================================================
# The web server's own lines (PRD-282 US-301)
# =============================================================================
# With LOG_FORMAT=json (any case, spaces around it), uvicorn's supervising process writes
# JSON too: uvicorn reads UVICORN_LOG_CONFIG (--log-config). Any other value, or a log
# configuration of the operator's own, and nothing is set.
SERVER_JSON_LOG_CONFIG="core/monitoring/server_log_config.json"

select_server_log_config() {
    log_format=$(printf '%s' "${LOG_FORMAT:-}" | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//' | tr '[:upper:]' '[:lower:]')
    if [ "$log_format" = "json" ] && [ -z "${UVICORN_LOG_CONFIG:-}" ] && [ -f "$PWD/$SERVER_JSON_LOG_CONFIG" ]; then
        export UVICORN_LOG_CONFIG="$PWD/$SERVER_JSON_LOG_CONFIG"
    fi
}

# =============================================================================
# Main Execution
# =============================================================================
# PRD-262 US-037: no command but `migrate` starts on a CHANGE_ME placeholder secret.
# The guard, next to this script, names the placeholders, prints how to rotate them
# and exits 1; an unset or empty value passes.
[ "${1:-}" = "migrate" ] || "$(dirname "$0")/docker-secrets-guard.sh"

if [ "${1:-}" = "migrate" ]; then
    LIFECYCLE_MODE=migrate
    run_lifecycle
    echo ""
    echo "✅ Migrate complete — database is initialized, migrated and seeded"
    exit 0
fi

if is_server_command "$@"; then
    run_boot_steps
    resolve_web_concurrency "$@"
    select_server_log_config
fi

if [ "${AUTOMATOS_LIVENESS_WATCHDOG:-}" = "true" ]; then
    run_supervised "$@"
fi

# Execute the command: the image CMD (uvicorn), or a one-off
exec "$@"
