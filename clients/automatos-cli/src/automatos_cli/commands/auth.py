"""``automatos auth`` and ``automatos profile`` commands (PRD-302 US-302-02)."""
from __future__ import annotations

import os
import sys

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
from automatos_cli.errors import ConfigError
from automatos_cli.output import OutputMode, emit_data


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


@auth_group.command("login", help="Verify a server key against POST /api/v1/mcp and save a profile.")
@common_options
@click.option("--api-key-stdin", is_flag=True, help="Read the server key from stdin instead of a hidden prompt.")
@click.pass_obj
def auth_login(ctx: AppContext, api_key_stdin: bool) -> None:
    environ = ctx.env if ctx.env is not None else os.environ
    # Validate existing config.toml permissions upfront before prompting or making network calls.
    cfg = load_config(ctx.config_path, env=environ)
    login_url = (ctx.url or "").strip() or (environ.get(ENV_URL) or "").strip()
    if not login_url:
        raise ConfigError(f"Missing --url (or {ENV_URL}).")
    name = validate_profile_name(ctx.profile or environ.get(ENV_PROFILE) or DEFAULT_PROFILE_NAME)
    allow_http = ctx.allow_insecure_http or env_truthy(environ.get(ENV_ALLOW_INSECURE_HTTP))
    timeout = resolve_timeout(ctx.timeout, environ)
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


@auth_group.command("status", help="Show active profile, endpoint reachability, and callable tool count.")
@common_options
@click.pass_obj
def auth_status(ctx: AppContext) -> None:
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


@auth_group.command("logout", help="Remove the stored API key for a profile (keeps the profile URL).")
@common_options
@click.pass_obj
def auth_logout(ctx: AppContext) -> None:
    environ = ctx.env if ctx.env is not None else os.environ
    cfg = load_config(ctx.config_path, env=environ)
    target = ctx.profile or environ.get(ENV_PROFILE) or cfg.default_profile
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
