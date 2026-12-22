"""Tool routes of the workspace worker: exec, git and html-to-png.

Moved unchanged out of ``WorkspaceWorker._health_server`` (PRD-256 O2b); see
``worker_http``.
"""
from __future__ import annotations

from worker_http import json_response, open_workspace, read_json


async def exec_handler(request):
    """POST /workspaces/{workspace_id}/exec — run a sandboxed command."""
    from executor import WorkspaceToolExecutor

    ws_manager, refused = open_workspace(request)
    if refused is not None:
        return refused

    try:
        body = await read_json(request)
    except Exception:  # noqa: BLE001 — any unreadable body is a 400, as before the move (O2b)
        return json_response({"error": "Invalid JSON body"}, status=400)

    command = body.get("command", "").strip()
    if not command:
        return json_response({"error": "command is required"}, status=400)

    cwd = body.get("cwd")
    timeout = min(int(body.get("timeout", 120)), 300)

    executor = WorkspaceToolExecutor(ws_manager)
    result = await executor.execute_command(command, timeout=timeout, cwd=cwd)
    if result.get("sandbox_unavailable"):
        return json_response(result, status=503)
    return json_response(result)


# With a sandbox runner these reach the network, so they run through the worker's
# mirror (sandbox_git) rather than inside the workspace's container.
_NETWORK_OPS = frozenset({"push", "pull", "fetch"})


async def _sandbox_network_git(executor, operation: str, body: dict) -> dict:
    from sandbox_git import GitTransferError, SandboxGit, parse_remote_args

    from workspace_manager import SecurityError

    git = SandboxGit(executor.ws, executor.sandbox_client)
    args = body.get("args", "")
    try:
        cwd = executor.ws.relative_cwd(body.get("cwd"))
        branch, _ = parse_remote_args(operation, args) if operation != "push" else (None, False)
    except (GitTransferError, SecurityError) as exc:
        return {"exit_code": 1, "stdout": "", "stderr": str(exc), "error": str(exc)}
    if operation == "push":
        return await git.push(cwd, args)
    if operation == "pull":
        return await git.pull(cwd, branch)
    return await git.fetch(cwd)


async def git_handler(request):
    """POST /workspaces/{workspace_id}/git — execute a git operation."""
    from executor import WorkspaceToolExecutor

    ws_manager, refused = open_workspace(request)
    if refused is not None:
        return refused

    try:
        body = await read_json(request)
    except Exception:  # noqa: BLE001 — any unreadable body is a 400, as before the move (O2b)
        return json_response({"error": "Invalid JSON body"}, status=400)

    operation = body.get("operation", "").strip()
    allowed_ops = {
        "status", "diff", "add", "commit", "push", "pull",
        "log", "branch", "checkout", "stash", "show", "blame", "fetch",
        "clone",
    }
    if not operation:
        return json_response({"error": "operation is required"}, status=400)
    if operation not in allowed_ops:
        return json_response(
            {"error": f"Operation '{operation}' not allowed. Allowed: {', '.join(sorted(allowed_ops))}"},
            status=400,
        )

    executor = WorkspaceToolExecutor(ws_manager)

    if operation == "clone":
        repo_url = body.get("args", "").strip()
        if not repo_url:
            return json_response({"error": "args must contain the repo URL"}, status=400)
        result = await executor._git_clone(
            repo_url=repo_url,
            branch=body.get("branch"),
            shallow=True,
        )
    elif operation in _NETWORK_OPS and executor.uses_sandbox():
        result = await _sandbox_network_git(executor, operation, body)
    else:
        cwd = body.get("cwd")
        args = body.get("args", "")
        command = f"git {operation} {args}".strip()
        result = await executor.execute_command(command, timeout=120, cwd=cwd)
    if result.get("sandbox_unavailable"):
        return json_response(result, status=503)
    return json_response(result)


async def html_to_png_handler(request):
    """POST /workspaces/{workspace_id}/html-to-png — render HTML → PNG.

    Body:
        {
          "url": "file:///workspaces/{id}/deliverables/charts/revenue.html",
          "viewport": {"w": 1080, "h": 1350},
          "output_path": "deliverables/charts/2026-04-29/revenue.png",
          "wait_for": "[data-render-ready='true']",   # optional
          "full_page": false                            # optional
        }

    Response: see WorkspaceToolExecutor.html_to_png().
    """
    from executor import WorkspaceToolExecutor

    ws_manager, refused = open_workspace(request)
    if refused is not None:
        return refused

    try:
        body = await read_json(request)
    except Exception:  # noqa: BLE001 — any unreadable body is a 400, as before the move (O2b)
        return json_response({"error": "Invalid JSON body"}, status=400)

    url = (body.get("url") or "").strip()
    output_path = (body.get("output_path") or "").strip()
    viewport = body.get("viewport") or {}
    wait_for = body.get("wait_for", "[data-render-ready='true']")
    full_page = bool(body.get("full_page", False))

    if not url:
        return json_response({"error": "url is required"}, status=400)
    if not output_path:
        return json_response({"error": "output_path is required"}, status=400)

    try:
        viewport_w = int(viewport.get("w", 0))
        viewport_h = int(viewport.get("h", 0))
    except (TypeError, ValueError):
        return json_response(
            {"error": "viewport.w and viewport.h must be integers"}, status=400,
        )

    executor = WorkspaceToolExecutor(ws_manager)
    result = await executor.html_to_png(
        url=url,
        viewport_w=viewport_w,
        viewport_h=viewport_h,
        output_path=output_path,
        wait_for=wait_for,
        full_page=full_page,
    )
    if not result.get("success"):
        # Validation errors → 400. Render errors (timeout, browser
        # crash) also → 400 since they're caller-fixable in practice.
        return json_response(result, status=400)
    return json_response(result)
