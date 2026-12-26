"""
Shell, HTTP, and SSH executors.
Extracted from unified_executor.py.
"""

import logging
from typing import Any, Dict, Optional, Tuple
from uuid import UUID

from core.security.ssh_host_keys import apply_trust_on_first_use_policy
from core.security.web_access import operator_host_async
from modules.tools.discovery.room_reads import runs_off_the_room
from modules.tools.execution.agent_request import marks_an_agent_request
from modules.tools.execution.http_hosts import (
    HostNotAllowed,
    allowed_http_hosts,
    is_loopback_host,
    loopback_allowed,
    refuse_hosts_off_the_list,
    verifies_tls,
)

logger = logging.getLogger(__name__)


@runs_off_the_room  # PRD-289 §5.6: in a room's turn no command runs
async def execute_shell(
    executor,
    tool_name: str,
    parameters: Dict[str, Any],
    agent_id: int,
) -> Dict[str, Any]:
    """Execute shell commands via AgentActionExecutor."""
    success, output = executor.action_executor.execute_command(
        parameters.get('command', ''),
        timeout=parameters.get('timeout', 30)
    )
    return {
        "success": success,
        "action": "execute_command",
        "params": parameters,
        "result": output
    }


def _get_allowed_http_domains():
    """The hosts ``http_request`` may call: the install's own, and Automatos's public two outside ``enterprise`` (PRD-277 D-12)."""
    return set(allowed_http_hosts())


def _response_body(resp: Any) -> Any:
    """The response's body: its JSON when it says it is JSON and parses, else its first 50,000 characters."""
    if "application/json" in resp.headers.get("content-type", ""):
        try:
            return resp.json()
        except ValueError:  # not JSON after all (json.JSONDecodeError and UnicodeDecodeError are both ValueError)
            return resp.text[:50_000]
    return resp.text[:50_000]


@marks_an_agent_request  # PRD-264 EUAI-07: the platform's email routes know an agent asked
@runs_off_the_room  # PRD-289 §5.6: in a room's turn no request is sent (inside the marker, which only sets a header)
async def execute_http_request(
    executor,
    tool_name: str,
    parameters: Dict[str, Any],
    agent_id: int,
    workspace_id: Optional[UUID] = None,
    trace_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Execute an HTTP request to a whitelisted domain.

    Used by agents to test API endpoints, check health, and verify responses.
    Domain-restricted to prevent SSRF.
    """
    import httpx
    import time
    from urllib.parse import urlparse

    url = (parameters.get("url") or "").strip()
    method = (parameters.get("method") or "GET").upper()
    headers = parameters.get("headers") or {}
    body = parameters.get("body") or {}
    timeout = min(parameters.get("timeout", 30), 120)

    if not url:
        return {"success": False, "error": "Missing required parameter: url", "tool": tool_name}

    # Validate scheme & domain against allowlist (loopback refused by default)
    try:
        parsed = urlparse(url)
        scheme = (parsed.scheme or "").lower()
        if scheme not in {"http", "https"}:
            return {"success": False, "error": f"Invalid URL scheme '{scheme}': only http and https are allowed", "tool": tool_name}
        hostname = (parsed.hostname or "").lower()
        if not hostname:
            return {"success": False, "error": "Invalid URL: no hostname", "tool": tool_name}

        allowed = _get_allowed_http_domains()
        if (not loopback_allowed() and is_loopback_host(hostname)) or hostname not in allowed:
            return {
                "success": False,
                "error": (
                    f"Domain '{hostname}' is not whitelisted. "
                    f"Allowed: {', '.join(sorted(allowed))}"
                ),
                "tool": tool_name,
            }
    except Exception as e:
        return {"success": False, "error": f"Invalid URL: {e}", "tool": tool_name}

    if method not in {"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"}:
        return {"success": False, "error": f"Invalid HTTP method: {method}", "tool": tool_name}

    logger.info(
        f"[http_request] {method} {url} agent={agent_id} "
        f"workspace={workspace_id} headers_keys={list(headers.keys())}"
    )

    t0 = time.time()
    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(timeout),
            follow_redirects=True,
            event_hooks={"request": [refuse_hosts_off_the_list]},  # every redirect hop too (#1656)
            verify=verifies_tls(),
        ) as client:
            # Build request kwargs
            kwargs: Dict[str, Any] = {"headers": headers}
            if method in {"POST", "PUT", "PATCH"} and body:
                kwargs["json"] = body

            resp = await client.request(method, url, **kwargs)

        duration_ms = int((time.time() - t0) * 1000)
        resp_body = _response_body(resp)

        result = {
            "success": True,
            "tool": tool_name,
            "status_code": resp.status_code,
            "response_headers": dict(resp.headers),
            "body": resp_body,
            "duration_ms": duration_ms,
            "url": url,
            "method": method,
        }

        logger.info(
            f"[http_request] {method} {url} -> {resp.status_code} "
            f"in {duration_ms}ms (body_len={len(str(resp_body))})"
        )
        return result

    except HostNotAllowed as e:
        logger.warning(f"[http_request] {method} {url} redirected off the list to {e.host}; refused")
        return {
            "success": False,
            "error": f"{e}. Allowed: {', '.join(sorted(_get_allowed_http_domains()))}",
            "tool": tool_name,
            "url": url,
            "duration_ms": int((time.time() - t0) * 1000),
        }
    except httpx.TimeoutException:
        return {
            "success": False,
            "error": f"Request timed out after {timeout}s",
            "tool": tool_name,
            "url": url,
            "duration_ms": int((time.time() - t0) * 1000),
        }
    except httpx.ConnectError as e:
        return {
            "success": False,
            "error": f"Connection failed: {e}",
            "tool": tool_name,
            "url": url,
            "duration_ms": int((time.time() - t0) * 1000),
        }
    except Exception as e:
        logger.error(f"[http_request] Error: {e}", exc_info=True)
        return {
            "success": False,
            "error": str(e),
            "tool": tool_name,
            "url": url,
            "duration_ms": int((time.time() - t0) * 1000),
        }


def _resolve_stored_ssh_credential(
    executor, workspace_id: Optional[UUID], credential_id: Any, tool_name: str,
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Look up a workspace-scoped stored SSH credential and return its connection fields.

    Enforces workspace ownership (failing closed when ``workspace_id`` is missing) and
    restricts lookup to SSH credential types so non-SSH secrets cannot be redirected.
    """
    from core.credentials.service import CredentialNotFoundError, CredentialStore, CredentialValidationError
    from core.credentials.type_uses import SSH_TYPES

    not_found = {"success": False, "error": f"Credential {credential_id} not found", "tool": tool_name}
    if not workspace_id:
        return None, not_found
    try:
        store = CredentialStore(executor.db)
        cred = store.get_credential(int(credential_id))
        if cred is None or cred.workspace_id is None or str(cred.workspace_id) != str(workspace_id):
            return None, not_found
        cred_type = getattr(cred, "credential_type", None)
        type_name = getattr(cred_type, "name", None) if cred_type is not None else None
        if type_name and type_name not in SSH_TYPES:
            return None, {"success": False, "error": "Credential is not an SSH credential", "tool": tool_name}
        cred_data = store.get_decrypted_credential(cred.id, service_name="ssh_execute")
    except (CredentialNotFoundError, ValueError):
        return None, not_found
    except CredentialValidationError as refused:  # inactive or expired: the store's own words
        return None, {"success": False, "error": str(refused), "tool": tool_name}
    except Exception:  # noqa: BLE001 — logged, and reported as a clear lookup failure
        logger.exception("[ssh_execute] Credential lookup failed for credential %s", credential_id)
        return None, {"success": False, "error": "Credential lookup failed", "tool": tool_name}
    return {
        "password": cred_data.get("password"),
        "private_key": cred_data.get("private_key") or cred_data.get("privateKey"),
        "username": cred_data.get("username"),
        "host": cred_data.get("host"),
        "port": cred_data.get("port"),
    }, None


def _parse_ssh_private_key(private_key: str):
    """Parse an RSA or Ed25519 PEM private key before opening any network socket."""
    import io
    import paramiko

    key_file = io.StringIO(private_key)
    try:
        return paramiko.RSAKey.from_private_key(key_file)
    except paramiko.ssh_exception.SSHException:
        key_file.seek(0)
        return paramiko.Ed25519Key.from_private_key(key_file)


def _connect_ssh_client(
    host: str, port: int, username: str, timeout: int,
    password: Optional[str], private_key: Optional[str],
    pinned_ip: Optional[str] = None,
):
    """Create and connect a paramiko SSH client using key or password auth.

    Parses key material before opening any socket so malformed keys never leak FDs,
    and connects directly to ``pinned_ip`` when provided to prevent DNS rebinding
    while preserving ``host`` for TOFU known_hosts verification.
    """
    import socket
    import paramiko

    connect_timeout = min(timeout, 30)
    connect_kwargs: Dict[str, Any] = {
        "hostname": host,
        "port": port,
        "username": username,
        "timeout": connect_timeout,
    }
    if private_key:
        connect_kwargs["pkey"] = _parse_ssh_private_key(private_key)
    elif password:
        connect_kwargs["password"] = password

    ssh = paramiko.SSHClient()
    apply_trust_on_first_use_policy(ssh)
    pinned_sock = None
    try:
        if pinned_ip:
            pinned_sock = socket.create_connection((pinned_ip, port), timeout=connect_timeout)
            connect_kwargs["sock"] = pinned_sock
        ssh.connect(**connect_kwargs)
    except Exception:
        ssh.close()
        if pinned_sock is not None:
            try:
                pinned_sock.close()
            except OSError:
                pass
        raise
    return ssh


def _run_ssh_command(
    ssh, command: str, timeout: int, tool_name: str, host: str, username: str, t0: float,
) -> Dict[str, Any]:
    """Run command over an open SSH connection and shape the success result."""
    import time

    try:
        _stdin, stdout, stderr = ssh.exec_command(command, timeout=timeout)
        exit_code = stdout.channel.recv_exit_status()
        stdout_text = stdout.read().decode("utf-8", errors="replace")
        stderr_text = stderr.read().decode("utf-8", errors="replace")
    finally:
        ssh.close()  # closed whether the command ran or raised (a read timeout included)

    duration_ms = int((time.time() - t0) * 1000)

    # Truncate large outputs
    max_output = 500_000
    if len(stdout_text) > max_output:
        stdout_text = stdout_text[:max_output] + "\n... (truncated)"
    if len(stderr_text) > max_output:
        stderr_text = stderr_text[:max_output] + "\n... (truncated)"

    result = {
        "success": exit_code == 0,
        "tool": tool_name,
        "exit_code": exit_code,
        "stdout": stdout_text,
        "stderr": stderr_text,
        "host": host,
        "command": command,
        "duration_ms": duration_ms,
    }

    logger.info(
        "[ssh_execute] exit_code=%s in %sms stdout_len=%s stderr_len=%s",
        exit_code,
        duration_ms,
        len(stdout_text),
        len(stderr_text),
    )
    return result


def _ssh_error_response(exc: Exception, tool_name: str, host: str, t0: float, timeout: int) -> Dict[str, Any]:
    """Shape the error response for an exception raised while running an SSH command."""
    import time

    duration_ms = int((time.time() - t0) * 1000)

    if isinstance(exc, ImportError):
        return {"success": False, "error": "paramiko package not installed", "tool": tool_name}

    import paramiko  # safe here: exc is not an ImportError, so this succeeded earlier

    if isinstance(exc, paramiko.AuthenticationException):
        return {
            "success": False,
            "error": "SSH authentication failed -- check username/password/key",
            "tool": tool_name,
            "host": host,
            "duration_ms": duration_ms,
        }
    if isinstance(exc, paramiko.SSHException):
        return {
            "success": False,
            "error": f"SSH error: {exc}",
            "tool": tool_name,
            "host": host,
            "duration_ms": duration_ms,
        }
    if isinstance(exc, TimeoutError):
        return {
            "success": False,
            "error": f"SSH command timed out after {timeout}s",
            "tool": tool_name,
            "host": host,
            "duration_ms": duration_ms,
        }

    logger.error(f"[ssh_execute] Error: {exc}", exc_info=True)
    return {
        "success": False,
        "error": str(exc),
        "tool": tool_name,
        "host": host,
        "duration_ms": duration_ms,
    }


def _normalize_ssh_host(value: Any) -> str:
    return str(value or "").strip().strip("[]").lower().rstrip(".")


def _parse_bounded_int(raw: Any, default: int, *, low: int, high: int, name: str, tool_name: str) -> Tuple[Optional[int], Optional[Dict[str, Any]]]:
    val = default if raw in (None, "") else raw
    if isinstance(val, bool):
        return None, {"success": False, "error": f"Invalid {name}: must be an integer between {low} and {high}", "tool": tool_name}
    try:
        parsed = int(val)
    except (TypeError, ValueError):
        return None, {"success": False, "error": f"Invalid {name}: must be an integer between {low} and {high}", "tool": tool_name}
    if not low <= parsed <= high:
        return None, {"success": False, "error": f"Invalid {name}: must be between {low} and {high}", "tool": tool_name}
    return parsed, None


def _bind_stored_ssh_fields(
    parameters: Dict[str, Any],
    cred_fields: Dict[str, Any],
    tool_name: str,
) -> Tuple[Optional[Tuple[str, int, str]], Optional[Dict[str, Any]]]:
    """Bind host, port, and username strictly from the stored SSH credential; refuse mismatches."""
    cred_host = str(cred_fields.get("host") or "").strip()
    if not cred_host:
        return None, {
            "success": False,
            "error": "Stored SSH credential must define a pinned host; refusing to send credentials to an arbitrary host",
            "tool": tool_name,
        }
    req_host = (parameters.get("host") or "").strip()
    if req_host and _normalize_ssh_host(req_host) != _normalize_ssh_host(cred_host):
        return None, {"success": False, "error": "Requested host does not match the stored SSH credential's pinned host", "tool": tool_name}

    cred_port, port_err = _parse_bounded_int(cred_fields.get("port"), 22, low=1, high=65535, name="port", tool_name=tool_name)
    if port_err:
        return None, port_err
    if parameters.get("port") is not None:
        req_port, req_port_err = _parse_bounded_int(parameters.get("port"), cred_port, low=1, high=65535, name="port", tool_name=tool_name)
        if req_port_err:
            return None, req_port_err
        if req_port != cred_port:
            return None, {"success": False, "error": "Requested port does not match the stored SSH credential's pinned port", "tool": tool_name}

    cred_user = str(cred_fields.get("username") or "").strip() or "automatos"
    req_user = str(parameters.get("username") or "").strip()
    if req_user and req_user != cred_user:
        return None, {"success": False, "error": "Requested username does not match the stored SSH credential's username", "tool": tool_name}
    return (cred_host, cred_port, cred_user), None


def _prepare_ssh_params(
    executor,
    parameters: Dict[str, Any],
    workspace_id: Optional[UUID],
    tool_name: str,
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Validate parameters and resolve any workspace-scoped stored SSH credential."""
    command = (parameters.get("command") or "").strip()
    if not command:
        return None, {"success": False, "error": "Missing required parameter: command", "tool": tool_name}
    timeout, timeout_err = _parse_bounded_int(parameters.get("timeout"), 60, low=1, high=300, name="timeout", tool_name=tool_name)
    if timeout_err:
        return None, timeout_err

    password = parameters.get("password")
    private_key = parameters.get("private_key")
    credential_id = parameters.get("credential_id")
    if credential_id and (password or private_key):
        return None, {"success": False, "error": "Provide either credential_id or inline password/private_key, not both", "tool": tool_name}

    if credential_id:
        cred_fields, cred_error = _resolve_stored_ssh_credential(executor, workspace_id, credential_id, tool_name)
        if cred_error:
            return None, cred_error
        bound, bind_error = _bind_stored_ssh_fields(parameters, cred_fields, tool_name)
        if bind_error:
            return None, bind_error
        host, port, username = bound
        password, private_key = cred_fields["password"], cred_fields["private_key"]
        logger.info("[ssh_execute] Using stored credential %s", credential_id)
    else:
        host = (parameters.get("host") or "").strip()
        if not host:
            return None, {"success": False, "error": "Missing required parameter: host", "tool": tool_name}
        port, port_err = _parse_bounded_int(parameters.get("port"), 22, low=1, high=65535, name="port", tool_name=tool_name)
        if port_err:
            return None, port_err
        username = (parameters.get("username") or "automatos").strip() or "automatos"

    if not password and not private_key:
        return None, {
            "success": False,
            "error": "SSH authentication required: provide password, private_key, or credential_id",
            "tool": tool_name,
        }
    return {
        "host": host, "port": port, "username": username, "command": command,
        "timeout": timeout, "password": password, "private_key": private_key,
        "credential_id": credential_id,
    }, None


def _connect_and_run_ssh(
    params: Dict[str, Any], tool_name: str, pinned_ip: Optional[str], t0: float,
) -> Dict[str, Any]:
    """Run blocking Paramiko connect + command off the asyncio event loop."""
    ssh = _connect_ssh_client(
        params["host"], params["port"], params["username"], params["timeout"],
        params["password"], params["private_key"], pinned_ip=pinned_ip,
    )
    return _run_ssh_command(ssh, params["command"], params["timeout"], tool_name, params["host"], params["username"], t0)


@runs_off_the_room  # PRD-289 §5.6: in a room's turn no remote command runs
async def execute_ssh(
    executor,
    tool_name: str,
    parameters: Dict[str, Any],
    agent_id: int,
    workspace_id: Optional[UUID] = None,
    trace_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute a command on a remote server via SSH with outbound-host pinning and stored-host binding."""
    import asyncio
    import time

    params, error = _prepare_ssh_params(executor, parameters, workspace_id, tool_name)
    if error:
        return error

    target = await operator_host_async(params["host"], params["port"], purpose="partner")
    if not target.ok:
        return {
            "success": False,
            "error": f"SSH target blocked by outbound policy: {target.reason}",
            "tool": tool_name,
            "host": params["host"],
        }

    logger.info(
        "[ssh_execute] agent=%s timeout=%ss credential_id=%s",
        agent_id, params["timeout"], params["credential_id"],
    )
    t0 = time.time()
    try:
        pinned_ip = target.ip if target.pinned else None
        return await asyncio.to_thread(_connect_and_run_ssh, params, tool_name, pinned_ip, t0)
    except Exception as e:  # noqa: BLE001 — formatted into structured SSH tool error response
        return _ssh_error_response(e, tool_name, params["host"], t0, params["timeout"])
