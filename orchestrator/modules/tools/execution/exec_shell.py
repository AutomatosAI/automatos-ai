"""
Shell, HTTP, and SSH executors.
Extracted from unified_executor.py.
"""

import logging
from typing import Any, Dict, Optional, Tuple
from uuid import UUID

from core.security.ssh_host_keys import apply_trust_on_first_use_policy
from modules.tools.discovery.room_reads import runs_off_the_room
from modules.tools.execution.agent_request import marks_an_agent_request
from modules.tools.execution.http_hosts import (
    HostNotAllowed,
    allowed_http_hosts,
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

    # Validate domain against whitelist
    try:
        parsed = urlparse(url)
        hostname = (parsed.hostname or "").lower()
        if not hostname:
            return {"success": False, "error": "Invalid URL: no hostname", "tool": tool_name}

        allowed = _get_allowed_http_domains()
        if hostname not in allowed:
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
    """Look up a stored SSH credential and return its connection field overrides.

    Through the credential store (CodeRabbit on #1448: this read a ``StoredCredential``
    model that does not exist, so a stored credential never worked): the credential must
    be this workspace's, and the store refuses an inactive or expired one and audits the
    access. Another workspace's credential is "not found", as a missing one is.

    Returns (fields, None) on success, or (None, error_response) on failure.
    """
    from core.credentials.service import CredentialNotFoundError, CredentialStore, CredentialValidationError

    not_found = {"success": False, "error": f"Credential {credential_id} not found", "tool": tool_name}
    try:
        store = CredentialStore(executor.db)
        cred = store.get_credential(int(credential_id))
        if cred is None or str(cred.workspace_id) != str(workspace_id):
            return None, not_found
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


def _connect_ssh_client(
    host: str, port: int, username: str, timeout: int,
    password: Optional[str], private_key: Optional[str],
):
    """Create and connect a paramiko SSH client using key or password auth."""
    import io
    import paramiko

    ssh = paramiko.SSHClient()
    apply_trust_on_first_use_policy(ssh)

    connect_kwargs: Dict[str, Any] = {
        "hostname": host,
        "port": port,
        "username": username,
        "timeout": min(timeout, 30),  # Connection timeout
    }

    if private_key:
        # Parse PEM key
        key_file = io.StringIO(private_key)
        try:
            pkey = paramiko.RSAKey.from_private_key(key_file)
        except paramiko.ssh_exception.SSHException:
            key_file.seek(0)
            pkey = paramiko.Ed25519Key.from_private_key(key_file)
        connect_kwargs["pkey"] = pkey
    elif password:
        connect_kwargs["password"] = password

    try:
        ssh.connect(**connect_kwargs)
    except Exception:
        ssh.close()  # a failed connect never leaves the client open (CodeRabbit on #1448)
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


@runs_off_the_room  # PRD-289 §5.6: in a room's turn no remote command runs
async def execute_ssh(
    executor,
    tool_name: str,
    parameters: Dict[str, Any],
    agent_id: int,
    workspace_id: Optional[UUID] = None,
    trace_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Execute a command on a remote server via SSH using paramiko.

    Supports password auth, private key auth, and stored credential lookup.
    """
    import time

    host = (parameters.get("host") or "").strip()
    command = (parameters.get("command") or "").strip()
    username = parameters.get("username", "automatos")
    port = int(parameters.get("port", 22))
    password = parameters.get("password")
    private_key = parameters.get("private_key")
    credential_id = parameters.get("credential_id")
    timeout = min(int(parameters.get("timeout", 60)), 300)

    if not host:
        return {"success": False, "error": "Missing required parameter: host", "tool": tool_name}
    if not command:
        return {"success": False, "error": "Missing required parameter: command", "tool": tool_name}

    # Resolve stored credential if provided
    if credential_id and not password and not private_key:
        cred_fields, cred_error = _resolve_stored_ssh_credential(executor, workspace_id, credential_id, tool_name)
        if cred_error:
            return cred_error
        password = cred_fields["password"]
        private_key = cred_fields["private_key"]
        username = cred_fields["username"] or username
        host = cred_fields["host"] or host
        port = int(cred_fields["port"] or port)
        logger.info(f"[ssh_execute] Using stored credential {credential_id}")

    if not password and not private_key:
        return {
            "success": False,
            "error": "SSH authentication required: provide password, private_key, or credential_id",
            "tool": tool_name,
        }

    logger.info(
        "[ssh_execute] agent=%s timeout=%ss credential_id=%s",
        agent_id,
        timeout,
        credential_id,
    )

    t0 = time.time()
    try:
        ssh = _connect_ssh_client(host, port, username, timeout, password, private_key)
        return _run_ssh_command(ssh, command, timeout, tool_name, host, username, t0)
    except Exception as e:
        return _ssh_error_response(e, tool_name, host, t0, timeout)
