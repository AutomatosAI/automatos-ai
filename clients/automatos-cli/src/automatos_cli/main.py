"""Root Click CLI entry point and canonical error/exit-code boundary (PRD-302 §5.2, §5.5)."""
from __future__ import annotations

import os
import sys
from typing import Optional

import click

from automatos_cli import __version__
from automatos_cli.commands.actions import actions_group, call_cmd, find_cmd
from automatos_cli.commands.alerts import alerts_group
from automatos_cli.commands.approvals import approvals_group
from automatos_cli.commands.auth import auth_group, profile_group
from automatos_cli.commands.chat import chat_cmd
from automatos_cli.commands.connections import connections_group
from automatos_cli.commands.credentials import credentials_group
from automatos_cli.commands.dashboards import dashboards_group
from automatos_cli.commands.datasources import datasources_group
from automatos_cli.commands.guide import agent_guide_cmd
from automatos_cli.commands.knowledge import deliverables_group, docs_group, memory_group
from automatos_cli.commands.options import common_options
from automatos_cli.commands.pdlc import pdlc_group
from automatos_cli.commands.tasks import tasks_group
from automatos_cli.commands.work import agents_group, missions_group, playbooks_group
from automatos_cli.commands.workflows import workflows_group
from automatos_cli.commands.trajectories import trajectories_group
from automatos_cli.config import ENV_API_KEY, redact_secret
from automatos_cli.context import AppContext
from automatos_cli.errors import CliError
from automatos_cli.exit_codes import ExitCode
from automatos_cli.output import emit_error, resolve_output_mode
from automatos_cli.session import ENV_SESSION_TOKEN


def _active_secret(ctx_obj: AppContext) -> Optional[str]:
    if ctx_obj.active_secret:
        return ctx_obj.active_secret
    environ = ctx_obj.env if ctx_obj.env is not None else os.environ
    return (environ.get(ENV_SESSION_TOKEN) or "").strip() or (environ.get(ENV_API_KEY) or "").strip() or None


def _handle_cli_exception(exc: Exception, ctx_obj: AppContext) -> int:
    secret = _active_secret(ctx_obj)
    mode = ctx_obj.output_mode
    if isinstance(exc, click.UsageError):
        err = CliError(exc.format_message(), exit_code=ExitCode.AUTH_OR_USAGE, code="usage_error")
    elif isinstance(exc, click.ClickException):
        err = CliError(exc.format_message(), exit_code=ExitCode.ACTION_ERROR, code="cli_error")
    elif isinstance(exc, CliError):
        err = exc
    else:
        msg = redact_secret(f"Unexpected error: {exc}", secret)
        err = CliError(msg, exit_code=ExitCode.ACTION_ERROR, code="internal_error")
    emit_error(err, mode, secret=secret)
    return int(err.exit_code)


class AutomatosGroup(click.Group):
    """Click group that maps CLI errors, usage errors, and SIGINT to PRD-302 exit codes."""

    def main(self, *args: object, standalone_mode: bool = True, **kwargs: object) -> object:
        if not standalone_mode:
            return super().main(*args, standalone_mode=False, **kwargs)
        existing = kwargs.get("obj")
        ctx_obj = existing if isinstance(existing, AppContext) else AppContext(output_mode=resolve_output_mode())
        kwargs["obj"] = ctx_obj
        try:
            return super().main(*args, standalone_mode=False, **kwargs)
        except SystemExit:
            raise
        except (KeyboardInterrupt, click.Abort):
            sys.stderr.write("Interrupted.\n")
            sys.exit(int(ExitCode.INTERRUPTED))
        except Exception as exc:  # noqa: BLE001 — canonical exit code & secret redaction boundary
            sys.exit(_handle_cli_exception(exc, ctx_obj))


@click.group(
    cls=AutomatosGroup,
    context_settings={"help_option_names": ["-h", "--help"]},
    help="Automatos CLI — drive a workspace from the command line alongside MCP.",
)
@click.version_option(__version__, "-V", "--version", prog_name="automatos")
@common_options
def cli() -> None:
    pass


cli.add_command(auth_group, name="auth")
cli.add_command(profile_group, name="profile")
cli.add_command(find_cmd, name="find")
cli.add_command(actions_group, name="actions")
cli.add_command(call_cmd, name="call")
cli.add_command(tasks_group, name="tasks")
cli.add_command(approvals_group, name="approvals")
cli.add_command(agents_group, name="agents")
cli.add_command(chat_cmd, name="chat")
cli.add_command(playbooks_group, name="playbooks")
cli.add_command(missions_group, name="missions")
cli.add_command(docs_group, name="docs")
cli.add_command(deliverables_group, name="deliverables")
cli.add_command(memory_group, name="memory")
cli.add_command(dashboards_group, name="dashboards")
cli.add_command(connections_group, name="connections")
cli.add_command(credentials_group, name="credentials")
cli.add_command(datasources_group, name="datasources")
cli.add_command(alerts_group, name="alerts")
cli.add_command(pdlc_group, name="pdlc")
cli.add_command(workflows_group, name="workflows")
cli.add_command(trajectories_group, name="trajectory")
cli.add_command(agent_guide_cmd, name="agent-guide")


__all__ = ["cli"]
