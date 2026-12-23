"""Shared Click options accepted both before and after subcommands (PRD-302 §5.5)."""
from __future__ import annotations

from typing import Any, Callable, TypeVar

import click

from automatos_cli.context import AppContext
from automatos_cli.output import OutputMode

F = TypeVar("F", bound=Callable[..., Any])


def _app_ctx(ctx: click.Context) -> AppContext:
    if not isinstance(ctx.obj, AppContext):
        ctx.obj = AppContext(output_mode=OutputMode.TABLE)
    return ctx.obj


def _set_mode(mode: OutputMode) -> Callable[[click.Context, click.Parameter, bool], None]:
    def _cb(ctx: click.Context, _param: click.Parameter, value: bool) -> None:
        if value:
            _app_ctx(ctx).output_mode = mode
    return _cb


def _set_attr(attr: str) -> Callable[[click.Context, click.Parameter, Any], None]:
    def _cb(ctx: click.Context, _param: click.Parameter, value: Any) -> None:
        if value is not None and value is not False:
            setattr(_app_ctx(ctx), attr, value)
    return _cb


def common_options(fn: F) -> F:
    """Attach global output and connection options directly onto a command or group."""
    options = [
        click.option("--json", "as_json", is_flag=True, expose_value=False, is_eager=False,
                     callback=_set_mode(OutputMode.JSON), help="Output valid JSON to stdout."),
        click.option("-q", "--quiet", is_flag=True, expose_value=False, is_eager=False,
                     callback=_set_mode(OutputMode.QUIET), help="Output primary IDs only, one per line."),
        click.option("--raw", is_flag=True, expose_value=False, is_eager=False,
                     callback=_set_mode(OutputMode.RAW), help="Output verbatim JSON-RPC response payload."),
        click.option("--profile", "opt_profile", default=None, expose_value=False,
                     callback=_set_attr("profile"), help="Named profile from config.toml."),
        click.option("--url", "opt_url", default=None, expose_value=False,
                     callback=_set_attr("url"), help="Automatos API URL override."),
        click.option("--timeout", "opt_timeout", type=float, default=None, expose_value=False,
                     callback=_set_attr("timeout"), help="HTTP timeout in seconds."),
        click.option("--allow-insecure-http", is_flag=True, expose_value=False,
                     callback=_set_attr("allow_insecure_http"), help="Allow non-HTTPS URLs outside localhost."),
        click.option("-v", "--verbose", is_flag=True, expose_value=False,
                     callback=_set_attr("verbose"), help="Print redacted request diagnostics to stderr."),
    ]
    wrapped: Any = fn
    for opt in reversed(options):
        wrapped = opt(wrapped)
    return wrapped


__all__ = ["common_options"]
