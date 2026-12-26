"""``automatos auth`` and ``automatos profile`` commands (PRD-302 US-302-02)."""
from __future__ import annotations

import os
import re
import sys
from typing import Any, Dict, Mapping, Optional, Tuple
from urllib.parse import quote

import click

from automatos_cli.client import McpClient
from automatos_cli.commands.options import common_options
from automatos_cli.config import (
    DEFAULT_PROFILE_NAME,
    ENV_ALLOW_INSECURE_HTTP,
    ENV_PROFILE,
    ENV_URL,
    Profile,
    env_truthy,
    load_config,
    normalize_mcp_url,
    resolve_timeout,
    save_config,
    validate_api_key,
    validate_profile_name,
)
from automatos_cli.context import AppContext
from automatos_cli.errors import AuthError, CliError, ConfigError
from automatos_cli.output import OutputMode, emit_data
from automatos_cli.pkce_login import run_brokered_pkce_login
from automatos_cli.rest_client import HumanApiClient
from automatos_cli.session import (
    HumanSession,
    ResolvedHumanConnection,
    default_session_path,
    load_sessions,
    normalize_api_base_url,
    resolve_human_connection,
    save_sessions,
    validate_session_token,
)


@click.group(help="Authenticate and manage Automatos server-key credentials.")
def auth_group() -> None:
    pass


def _read_key_for_login(api_key_stdin: bool) -> str:
    if api_key_stdin:
        key = sys.stdin.read().strip()
    else:
        if not sys.stdin.isatty():
            raise ConfigError(
                "No terminal available for the hidden prompt; pipe the key with --api-key-stdin "
                "or set AUTOMATOS_API_KEY."
            )
        key = click.prompt("Automatos server key", hide_input=True, err=True).strip()
    return validate_api_key(key)


_SAFE_DEVICE_ID_RE = re.compile(r"^[A-Za-z0-9-]{1,128}$")


def _prompt_pairing_code() -> str:
    if not sys.stdin.isatty():
        return ""
    return click.prompt("One-time pairing code (Settings -> Phones & devices)", err=True).strip()


def _build_human_session(name: str, base_url: str, allow_http: bool, res: dict) -> HumanSession:
    mode = str(res.get("mode") or "oidc_broker")
    raw_token = str(res.get("session_token") or "")
    token = validate_session_token(raw_token) if (mode in ("oidc_broker", "local_paired") or raw_token) else ""
    who = res.get("whoami") if isinstance(res.get("whoami"), dict) else {}
    return HumanSession(
        profile=name,
        url=base_url,
        mode=mode,
        session_token=token,
        email=res.get("email") or who.get("email"),
        workspace_id=res.get("workspace_id") or who.get("workspace_id"),
        device_id=res.get("device_id") if isinstance(res.get("device_id"), str) else None,
        idle_expires_at=res.get("idle_expires_at"),
        absolute_expires_at=res.get("absolute_expires_at"),
        allow_insecure_http=allow_http,
    )


def _login_user_session(
    ctx: AppContext,
    login_url: str,
    name: str,
    allow_http: bool,
    timeout: float,
    no_browser: bool,
    pairing_code: Optional[str] = None,
) -> None:
    environ = ctx.env if ctx.env is not None else os.environ
    base_url = normalize_api_base_url(login_url, allow_insecure_http=allow_http)
    sess_path = default_session_path(ctx.config_path, environ)
    existing = load_sessions(sess_path, env=environ)
    res = run_brokered_pkce_login(
        base_url, timeout=timeout, allow_insecure_http=allow_http, open_browser=not no_browser,
        verbose=ctx.verbose, transport=ctx.transport, pairing_code=pairing_code,
        pairing_code_provider=_prompt_pairing_code,
        on_secret=lambda s: setattr(ctx, "active_secret", s) if s else None,
    )
    session = _build_human_session(name, base_url, allow_http, res)
    if session.session_token:
        ctx.active_secret = session.session_token
    existing[name] = session
    saved_path = save_sessions(existing, sess_path, env=environ)
    if ctx.output_mode == OutputMode.TABLE:
        click.echo(f"Signed in to {base_url} as {session.email or session.mode} (profile '{name}').")
        return
    emit_data(
        {
            "profile": name,
            "url": base_url,
            "mode": session.mode,
            "email": session.email,
            "workspace_id": session.workspace_id,
            "session_path": str(saved_path),
        },
        ctx.output_mode,
    )


@auth_group.command("login", help="Sign in with a server key (MCP) or as a human user (--user) via brokered PKCE.")
@common_options
@click.option("--api-key-stdin", is_flag=True, help="Read the server key from stdin instead of a hidden prompt.")
@click.option("--user", "as_user", is_flag=True, help="Sign in as a human user via browser PKCE (Enterprise/Local).")
@click.option("--no-browser", is_flag=True, help="Print the authorization URL instead of launching a browser.")
@click.option("--pairing-code", default=None, help="One-time pairing code for LOCAL_REMOTE_ACCESS=paired local installs.")
@click.pass_obj
def auth_login(ctx: AppContext, api_key_stdin: bool, as_user: bool, no_browser: bool, pairing_code: Optional[str]) -> None:
    environ = ctx.env if ctx.env is not None else os.environ
    # Validate existing config.toml permissions upfront before prompting or making network calls.
    cfg = load_config(ctx.config_path, env=environ)
    login_url = (ctx.url or "").strip() or (environ.get(ENV_URL) or "").strip()
    if not login_url:
        raise ConfigError(f"Missing --url (or {ENV_URL}).")
    name = validate_profile_name(ctx.profile or environ.get(ENV_PROFILE) or DEFAULT_PROFILE_NAME)
    allow_http = ctx.allow_insecure_http or env_truthy(environ.get(ENV_ALLOW_INSECURE_HTTP))
    timeout = resolve_timeout(ctx.timeout, environ)
    if as_user:
        if api_key_stdin:
            raise ConfigError("Do not combine --user with --api-key-stdin.")
        _login_user_session(ctx, login_url, name, allow_http, timeout, no_browser, pairing_code=pairing_code)
        return
    if pairing_code is not None:
        raise ConfigError("--pairing-code requires --user.")
    mcp_url = normalize_mcp_url(login_url, allow_insecure_http=allow_http)
    api_key = _read_key_for_login(api_key_stdin)
    ctx.active_secret = api_key

    with McpClient(
        mcp_url, api_key, timeout=timeout, allow_insecure_http=allow_http,
        verbose=ctx.verbose, transport=ctx.transport,
    ) as client:
        client.ping()
        tools = client.list_tools(all_tools=True)

    cfg.profiles[name] = Profile(name=name, url=mcp_url, api_key=api_key, allow_insecure_http=allow_http)
    if not cfg.default_profile or len(cfg.profiles) == 1:
        cfg.default_profile = name
    saved_path = save_config(cfg, ctx.config_path, env=environ)

    payload = {
        "profile": name,
        "url": mcp_url,
        "key_configured": True,
        "callable_tools": len(tools),
        "config_path": str(saved_path),
    }
    if ctx.output_mode == OutputMode.TABLE:
        click.echo(f"Logged in to {mcp_url} (profile '{name}', {len(tools)} callable tools).")
        return
    emit_data(payload, ctx.output_mode)


def _fetch_human_whoami(ctx: AppContext) -> Tuple[ResolvedHumanConnection, Dict[str, Any]]:
    environ = ctx.env if ctx.env is not None else os.environ
    conn = resolve_human_connection(
        url_flag=ctx.url,
        profile_flag=ctx.profile,
        timeout_flag=ctx.timeout,
        allow_insecure_http_flag=ctx.allow_insecure_http,
        config_path=ctx.config_path,
        env=environ,
    )
    if conn.session_token:
        ctx.active_secret = conn.session_token
    with HumanApiClient(
        conn.base_url,
        conn.session_token,
        workspace_id=conn.workspace_id,
        timeout=conn.timeout,
        allow_insecure_http=conn.allow_insecure_http,
        verbose=ctx.verbose,
        transport=ctx.transport,
    ) as client:
        who = client.request_json("GET", "/api/v1/auth/cli/whoami")
    if not isinstance(who, dict):
        raise AuthError("Server returned an invalid identity response from whoami.")
    return conn, who


@auth_group.command("status", help="Show active profile, endpoint reachability, and callable tool count (or --user human status).")
@common_options
@click.option("--user", "as_user", is_flag=True, help="Check the authenticated human user session instead of the server key.")
@click.pass_obj
def auth_status(ctx: AppContext, as_user: bool) -> None:
    if as_user:
        conn, who = _fetch_human_whoami(ctx)
        payload = {
            "profile": conn.profile_name or "(env)",
            "url": conn.base_url,
            "mode": conn.mode,
            "workspace_id": who.get("workspace_id") or conn.workspace_id,
            "email": who.get("email"),
            "authenticated": True,
        }
        rows = [(k, v) for k, v in payload.items()]
        emit_data(payload, ctx.output_mode, table_headers=("FIELD", "VALUE"), table_rows=rows)
        return
    conn = ctx.resolve()
    with McpClient(
        conn.url, conn.api_key, timeout=conn.timeout, allow_insecure_http=conn.allow_insecure_http,
        verbose=ctx.verbose, transport=ctx.transport,
    ) as client:
        client.ping()
        tools = client.list_tools(all_tools=True)

    payload = {
        "profile": conn.profile_name or "(env)",
        "url": conn.url,
        "key_configured": True,
        "reachable": True,
        "callable_tools": len(tools),
    }
    rows = [(k, v) for k, v in payload.items()]
    emit_data(payload, ctx.output_mode, table_headers=("FIELD", "VALUE"), table_rows=rows)


@auth_group.command("whoami", help="Show the currently authenticated human user session (zero secrets).")
@common_options
@click.pass_obj
def auth_whoami(ctx: AppContext) -> None:
    conn, who = _fetch_human_whoami(ctx)
    payload = {"profile": conn.profile_name or "(env)", "url": conn.base_url, "mode": conn.mode, **who}
    rows = [(k, v) for k, v in payload.items()]
    emit_data(payload, ctx.output_mode, table_headers=("FIELD", "VALUE"), table_rows=rows)


def _revoke_stored_human_session(ctx: AppContext, stored: HumanSession, environ: Mapping[str, str]) -> bool:
    if not (stored.session_token and stored.url):
        return False
    if stored.mode == "oidc_broker":
        method, path = "POST", "/api/v1/auth/sign-out"
    elif stored.mode == "local_paired" and isinstance(stored.device_id, str) and _SAFE_DEVICE_ID_RE.fullmatch(stored.device_id):
        method, path = "DELETE", f"/api/v1/mobile/devices/{quote(stored.device_id, safe='')}"
    else:
        return False
    ctx.active_secret = stored.session_token
    try:
        with HumanApiClient(
            stored.url,
            stored.session_token,
            workspace_id=stored.workspace_id,
            timeout=resolve_timeout(ctx.timeout, environ),
            allow_insecure_http=stored.allow_insecure_http or ctx.allow_insecure_http,
            verbose=ctx.verbose,
            transport=ctx.transport,
        ) as client:
            client.request_json(method, path)
            return True
    except CliError:
        return False


@auth_group.command("logout", help="Remove the stored API key (or --user human session) for a profile.")
@common_options
@click.option("--user", "as_user", is_flag=True, help="Clear the stored human session instead of the server key.")
@click.pass_obj
def auth_logout(ctx: AppContext, as_user: bool) -> None:
    environ = ctx.env if ctx.env is not None else os.environ
    cfg = load_config(ctx.config_path, env=environ)
    target = ctx.profile or environ.get(ENV_PROFILE) or cfg.default_profile or DEFAULT_PROFILE_NAME
    if as_user:
        sess_path = default_session_path(ctx.config_path, environ)
        sessions_map = load_sessions(sess_path, env=environ)
        if target not in sessions_map:
            raise ConfigError(f"No human session stored for profile '{target}'.")
        server_revoked = _revoke_stored_human_session(ctx, sessions_map[target], environ)
        del sessions_map[target]
        save_sessions(sessions_map, sess_path, env=environ)
        if ctx.output_mode == OutputMode.TABLE:
            suffix = " (server session revoked)" if server_revoked else ""
            click.echo(f"Cleared stored human session for profile '{target}'{suffix}.")
            return
        emit_data({"logged_out_user": target, "server_revoked": server_revoked}, ctx.output_mode)
        return
    if not target or target not in cfg.profiles:
        raise ConfigError(f"Profile '{target or '<none>'}' is not configured.")
    existing = cfg.profiles[target]
    cfg.profiles[target] = Profile(
        name=existing.name,
        url=existing.url,
        api_key="",
        allow_insecure_http=existing.allow_insecure_http,
    )
    save_config(cfg, ctx.config_path, env=environ)
    payload = {"logged_out": target, "default_profile": cfg.default_profile}
    if ctx.output_mode == OutputMode.TABLE:
        click.echo(f"Cleared stored API key for profile '{target}'.")
        return
    emit_data(payload, ctx.output_mode)


@click.group(help="Manage named Automatos workspace profiles.")
def profile_group() -> None:
    pass


@profile_group.command("list", help="List configured workspace profiles.")
@common_options
@click.pass_obj
def profile_list(ctx: AppContext) -> None:
    cfg = load_config(ctx.config_path, env=ctx.env)
    items = [
        {
            "name": name,
            "default": name == cfg.default_profile,
            "url": cfg.profiles[name].url,
            "key_configured": bool(cfg.profiles[name].api_key),
        }
        for name in sorted(cfg.profiles)
    ]
    rows = [(i["name"], "*" if i["default"] else "", i["url"], "yes" if i["key_configured"] else "no") for i in items]
    emit_data(items, ctx.output_mode, table_headers=("PROFILE", "DEFAULT", "URL", "KEY_CONFIGURED"), table_rows=rows)


@profile_group.command("use", help="Switch the default active profile.")
@common_options
@click.argument("name")
@click.pass_obj
def profile_use(ctx: AppContext, name: str) -> None:
    cfg = load_config(ctx.config_path, env=ctx.env)
    if name not in cfg.profiles:
        raise ConfigError(f"Profile '{name}' not found.")
    cfg.default_profile = name
    save_config(cfg, ctx.config_path, env=ctx.env)
    if ctx.output_mode == OutputMode.TABLE:
        click.echo(f"Active profile set to '{name}'.")
        return
    emit_data({"default_profile": name}, ctx.output_mode)


@profile_group.command("remove", help="Delete a configured profile.")
@common_options
@click.argument("name")
@click.pass_obj
def profile_remove(ctx: AppContext, name: str) -> None:
    cfg = load_config(ctx.config_path, env=ctx.env)
    if name not in cfg.profiles:
        raise ConfigError(f"Profile '{name}' not found.")
    del cfg.profiles[name]
    if cfg.default_profile == name:
        cfg.default_profile = None
        if cfg.profiles:
            sys.stderr.write(
                "No default profile is active; pass --profile <name> or run 'automatos profile use <name>'.\n"
            )
    save_config(cfg, ctx.config_path, env=ctx.env)
    if ctx.output_mode == OutputMode.TABLE:
        click.echo(f"Removed profile '{name}'.")
        return
    emit_data({"removed": name, "default_profile": cfg.default_profile}, ctx.output_mode)


__all__ = ["auth_group", "profile_group"]
