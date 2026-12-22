"""``automatos chat`` command for lean agents via ``chat_with_agent`` (PRD-302 US-302-07, D8, D9)."""
from __future__ import annotations

import sys
import uuid
from typing import Any, Dict, Mapping, Optional

import click

from automatos_cli.commands.options import common_options
from automatos_cli.config import redact_secret
from automatos_cli.context import AppContext
from automatos_cli.errors import ActionError, ConfigError, TransientError, TruncatedResponseError
from automatos_cli.output import OutputMode, emit_tool_result
from automatos_cli.waiting import CHAT_ACTION_TIMEOUT, warn_if_short_chat_timeout

CHAT_DEFAULT_TIMEOUT = CHAT_ACTION_TIMEOUT  # Strictly above server's TURN_WAIT_SECONDS = 90 (PRD-302 D9)


def _read_message(message: Optional[str], use_stdin: bool) -> str:
    if use_stdin and message is not None and message != "-":
        raise ConfigError("Pass either a message argument or --stdin, not both.")
    if use_stdin or message == "-":
        text = sys.stdin.read()
    elif message is not None:
        text = message
    else:
        raise ConfigError("Provide a message argument or pass --stdin / '-'.")
    if not text.strip():
        raise ConfigError("Chat message cannot be empty.")
    return text


def _print_repeat_hint(idem_key: str, secret: Optional[str]) -> None:
    hint = (
        f"idempotency_key: {idem_key}\n"
        f"To replay a completed turn, re-run with the EXACT same arguments and message source plus "
        f"--idempotency-key {idem_key} (do not add --chat-id, which changes the request hash). "
        "Note: repeating after a failed turn or past 15 minutes starts a new turn.\n"
    )
    sys.stderr.write(redact_secret(hint, secret))


def _extract_reply_text(data: Mapping[str, Any]) -> Optional[str]:
    for key in ("reply", "answer", "text"):
        val = data.get(key)
        if isinstance(val, str):
            return val
    return None


def _resolve_idempotency_key(idempotency_key: Optional[str]) -> str:
    if idempotency_key is None:
        return str(uuid.uuid4())
    cleaned = idempotency_key.strip()
    if not cleaned:
        raise ConfigError("--idempotency-key cannot be empty or whitespace.")
    return cleaned


@click.command("chat", help="Chat with a lean agent by public id (never Auto; single call, no unsafe auto-poll).")
@common_options
@click.argument("agent_public_id")
@click.argument("message", required=False, default=None)
@click.option("--chat-id", default=None, help="Continue an existing chat started by this server key.")
@click.option("--model", default=None, help="Model override (must be on key and agent allow-lists).")
@click.option("--end-user", "end_user_id", default=None, help="End-user id (consent must be on record).")
@click.option("--idempotency-key", default=None, help="Explicit idempotency key (auto-generated UUID if omitted).")
@click.option("--stdin", "use_stdin", is_flag=True, help="Read the chat message from stdin.")
@click.pass_obj
def chat_cmd(
    ctx: AppContext,
    agent_public_id: str,
    message: Optional[str],
    chat_id: Optional[str],
    model: Optional[str],
    end_user_id: Optional[str],
    idempotency_key: Optional[str],
    use_stdin: bool,
) -> None:
    body = _read_message(message, use_stdin)
    idem = _resolve_idempotency_key(idempotency_key)
    args: Dict[str, Any] = {"agent_id": agent_public_id, "message": body, "idempotency_key": idem}
    if chat_id is not None:
        args["chat_id"] = chat_id
    if model is not None:
        args["model"] = model
    if end_user_id is not None:
        args["end_user_id"] = end_user_id

    allow_trunc = ctx.output_mode == OutputMode.RAW
    with ctx.make_client(default_timeout=CHAT_DEFAULT_TIMEOUT, min_env_timeout=CHAT_DEFAULT_TIMEOUT) as client:
        warn_if_short_chat_timeout(ctx.timeout)
        try:
            res = client.call_tool("chat_with_agent", args, allow_truncated=allow_trunc)
        except (ActionError, TransientError, TruncatedResponseError) as exc:
            exc.extra["idempotency_key"] = idem
            _print_repeat_hint(idem, ctx.active_secret)
            raise
        except (KeyboardInterrupt, click.Abort):
            _print_repeat_hint(idem, ctx.active_secret)
            raise

    if ctx.output_mode == OutputMode.TABLE and isinstance(res.data, Mapping):
        reply = _extract_reply_text(res.data)
        if reply is not None:
            click.echo(reply)
            return
    emit_tool_result(res, ctx.output_mode)


__all__ = ["CHAT_DEFAULT_TIMEOUT", "chat_cmd"]
