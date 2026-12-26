"""
Workspace Tool Executor
=======================
PRD-56 Phase 2: Sandboxed command execution in physical workspaces.

All shell commands and file operations run through this executor,
which enforces:
- Command whitelist (only approved binaries)
- Path containment (all paths must stay within workspace)
- Output limits (stdout/stderr capped)
- Timeout enforcement
- Sandboxed environment variables (stripped PATH)

This is the security boundary for agent code execution on the worker.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import logging
import os
import re
import shlex
import time
from functools import partial
from pathlib import Path
from typing import Any, Dict, Optional

from bounded_process import run_bounded
from command_policy import ALLOWED_COMMANDS, BLOCKED_RE
from file_search import search
from repo_clone import clone_on_worker, pull_on_worker
from sandbox_client import WorkspaceSandboxClient, run_in_sandbox
from sandbox_git import SandboxGit
from url_guard import is_render_request_blocked, validate_http_url
from worker_config import max_binary_write_bytes, sandbox_runner_enabled
from workspace_manager import SecurityError, WorkspaceManager

logger = logging.getLogger(__name__)

# Maximum output sizes
MAX_STDOUT_BYTES = 100_000    # 100KB
MAX_STDERR_BYTES = 50_000     # 50KB

# Default command timeout
DEFAULT_TIMEOUT = 120         # 2 minutes
SEARCH_TIMEOUT = 30


class WorkspaceToolExecutor:
    """Sandboxed executor for shell commands and file operations.

    All operations are confined to a single workspace directory.
    Uses WorkspaceManager for path validation and security.
    """

    def __init__(
        self,
        workspace_manager: WorkspaceManager,
        sandbox_client: Optional[WorkspaceSandboxClient] = None,
    ) -> None:
        self.ws = workspace_manager
        # Set only by tests; in service the runner comes from SANDBOX_RUNNER_URL.
        self._sandbox_client = sandbox_client

    @property
    def sandbox_client(self) -> Optional[WorkspaceSandboxClient]:
        return self._sandbox_client

    def uses_sandbox(self) -> bool:
        """True when commands go to the sandbox runner (opt-in, SANDBOX_RUNNER_URL)."""
        return self._sandbox_client is not None or sandbox_runner_enabled()

    # =========================================================================
    # Shell command execution
    # =========================================================================

    async def execute_command(
        self,
        command: str,
        timeout: int = DEFAULT_TIMEOUT,
        cwd: Optional[str] = None,
        env_extras: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Execute a shell command within the workspace.

        Args:
            command: Shell command string to execute.
            timeout: Max seconds before kill.
            cwd: Working directory relative to workspace root. None = workspace root.
            env_extras: Additional env vars to set for this command.

        Returns:
            Dict with exit_code, stdout, stderr, duration_ms, truncated.
        """
        # 1. Validate command against whitelist
        validation = self._validate_command(command)
        if validation:
            return {"error": validation, "exit_code": -1, "stdout": "", "stderr": ""}

        # 2. Intercept `cd` — it's a shell builtin, not a binary, so we can't
        # subprocess it. Resolve + validate on the server and return the new
        # relative path (from workspace root) in stdout so the interactive
        # terminal can use it as the cwd for subsequent commands.
        cd_result = self._try_handle_cd(command, cwd)
        if cd_result is not None:
            return cd_result

        # A pipe, a redirect or a second command needs a shell. SECURITY: _validate_command
        # already checked each segment against the whitelist and the blocked patterns.
        needs_shell = any(op in command for op in ("|", "&&", "||", ";", ">", "<"))
        return await self._run(command, cwd=cwd, timeout=timeout, env_extras=env_extras, shell=needs_shell)

    async def search_files(self, pattern: str, *, include: str = "", path: str = ".") -> Dict[str, Any]:
        """``grep`` the files under ``path``; the same answer as ``execute_command``.

        ``pattern`` is an extended regular expression, or code as it is written (``file_search``).
        The command policy reads command lines a caller wrote. Here the program and its
        flags are fixed, and the caller's pattern and file filter are each one argument
        no shell interprets, so a ``|`` or a word such as "mount" is part of the pattern.
        """
        run = partial(self._run, cwd=path, timeout=SEARCH_TIMEOUT, shell=False)
        return await search(run, pattern, include)

    async def _run(
        self,
        command: str,
        *,
        cwd: Optional[str],
        timeout: int,
        shell: bool,
        env_extras: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Run a command line its caller has checked, in the workspace's container if there is one."""
        work_dir = self.ws.resolve_safe_path(cwd) if cwd else self.ws.root
        if not work_dir.exists():
            return {"error": f"Working directory does not exist: {cwd}", "exit_code": -1}

        # With a sandbox runner configured the command runs in this workspace's
        # container and never on this host (fail closed if the runner can't).
        if self.uses_sandbox():
            return await run_in_sandbox(
                self.ws, command, cwd=self.ws.relative_cwd(cwd), timeout=timeout, client=self._sandbox_client,
            )

        logger.info("Executing in %s: %r", self.ws.workspace_id[:8], command[:100])
        start = time.monotonic()
        try:
            done = await run_bounded(
                command if shell else shlex.split(command),
                cwd=str(work_dir), env=self._build_sandboxed_env(env_extras), timeout=timeout,
            )
        except Exception as e:
            logger.exception("Command execution error in %s", self.ws.workspace_id[:8])
            return {"exit_code": -1, "stdout": "", "stderr": str(e), "error": str(e)}

        duration_ms = int((time.monotonic() - start) * 1000)
        if done.timed_out:
            return {
                "exit_code": -1,
                "stdout": "",
                "stderr": f"Command timed out after {timeout}s",
                "duration_ms": duration_ms,
                "timed_out": True,
            }
        return {
            "exit_code": done.exit_code,
            "stdout": done.stdout[:MAX_STDOUT_BYTES].decode("utf-8", errors="replace"),
            "stderr": done.stderr[:MAX_STDERR_BYTES].decode("utf-8", errors="replace"),
            "duration_ms": duration_ms,
            "truncated": len(done.stdout) > MAX_STDOUT_BYTES or len(done.stderr) > MAX_STDERR_BYTES,
        }

    # =========================================================================
    # File operations (sandboxed)
    # =========================================================================

    async def read_file(self, path: str, max_bytes: int = 500_000) -> Dict[str, Any]:
        """Read a file from the workspace."""
        try:
            safe_path = self.ws.resolve_safe_path(path)
        except SecurityError as e:
            return {"error": str(e)}

        if not safe_path.exists():
            return {"error": f"File not found: {path}"}
        if not safe_path.is_file():
            return {"error": f"Not a file: {path}"}

        try:
            content = safe_path.read_bytes()
            truncated = len(content) > max_bytes
            return {
                "content": content[:max_bytes].decode("utf-8", errors="replace"),
                "size_bytes": len(content),
                "truncated": truncated,
                "path": str(safe_path.relative_to(self.ws.root)),
            }
        except Exception as e:
            return {"error": f"Read error: {e}"}

    async def write_file(self, path: str, content: Any) -> Dict[str, Any]:
        """Write a file to the workspace: text as given, or a piece of a binary file
        (``{"base64": ...}``, ``_write_chunk``) the platform sends a piece at a time."""
        if isinstance(content, dict):
            return self._write_chunk(path, content)
        try:
            safe_path = self.ws.resolve_safe_path(path)
        except SecurityError as e:
            return {"error": str(e)}

        try:
            safe_path.parent.mkdir(parents=True, exist_ok=True)
            safe_path.write_text(content)
            return {
                "written": True,
                "path": str(safe_path.relative_to(self.ws.root)),
                "size_bytes": len(content.encode()),
            }
        except Exception as e:
            return {"error": f"Write error: {e}"}

    def _write_chunk(self, path: str, chunk: Dict[str, Any]) -> Dict[str, Any]:
        """One piece of a binary file (a Socials picture or video): written over ``path``,
        or after what it holds when ``append`` is true, then moved to ``rename_to`` when
        that is given (the last piece), so the file is never seen half-written. Both
        paths stay inside the workspace; the file may not pass ``max_binary_write_bytes``."""
        try:
            target = self._inside(path)
            final = self._inside(chunk["rename_to"]) if chunk.get("rename_to") else None
            data = base64.b64decode(chunk.get("base64") or "", validate=True)
        except SecurityError as e:
            return {"error": str(e)}
        except (binascii.Error, ValueError, TypeError) as e:
            return {"error": f"Not a base64 piece: {e}"}
        append = chunk.get("append") is True
        size = (os.path.getsize(target) if append and os.path.exists(target) else 0) + len(data)
        if size > max_binary_write_bytes():
            return {"error": f"File too large (max {max_binary_write_bytes()} bytes)"}
        try:
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with open(target, "ab" if append else "wb") as handle:
                handle.write(data)
            if final is not None:
                os.makedirs(os.path.dirname(final), exist_ok=True)
                os.replace(target, final)
            done = final or target
            return {"written": True, "path": os.path.relpath(done, os.path.realpath(self.ws.root)), "size_bytes": size}
        except OSError as e:
            return {"error": f"Write error: {e}"}

    def _inside(self, relative: str) -> str:
        """``relative`` as a real path inside the workspace: the workspace's own checks
        (``resolve_safe_path``: null bytes, absolute paths, traversal, symlinks), then the
        real path's prefix, the guard CodeQL's path-injection query recognises."""
        self.ws.resolve_safe_path(relative)
        root = os.path.realpath(self.ws.root)
        target = os.path.realpath(os.path.join(root, relative))
        if not target.startswith(root + os.sep):
            raise SecurityError(f"Path traversal blocked: '{relative}' resolves outside the workspace")
        return target

    async def list_directory(self, path: str = ".") -> Dict[str, Any]:
        """List directory contents within the workspace."""
        try:
            safe_path = self.ws.resolve_safe_path(path)
        except SecurityError as e:
            return {"error": str(e)}

        if not safe_path.exists():
            return {"error": f"Directory not found: {path}"}
        if not safe_path.is_dir():
            return {"error": f"Not a directory: {path}"}

        entries = []
        for item in sorted(safe_path.iterdir()):
            try:
                stat = item.stat()
                entries.append({
                    "name": item.name,
                    "type": "dir" if item.is_dir() else "file",
                    "size": stat.st_size if item.is_file() else None,
                })
            except OSError:
                entries.append({"name": item.name, "type": "unknown"})

        return {
            "path": str(safe_path.relative_to(self.ws.root)),
            "entries": entries,
            "count": len(entries),
        }

    async def create_directory(self, path: str) -> Dict[str, Any]:
        """Create a directory within the workspace."""
        try:
            safe_path = self.ws.resolve_safe_path(path)
        except SecurityError as e:
            return {"error": str(e)}

        try:
            safe_path.mkdir(parents=True, exist_ok=True)
            return {
                "created": True,
                "path": str(safe_path.relative_to(self.ws.root)),
            }
        except Exception as e:
            return {"error": f"Create directory error: {e}"}

    # =========================================================================
    # Headless rendering — HTML → PNG
    # =========================================================================
    #
    # Powers the `workspace_html_to_png` tool. Renders an arbitrary URL (file://
    # or http(s)://) to a PNG inside the workspace, then returns the relative
    # path. The orchestrator's exec_workspace layer auto-registers the resulting
    # PNG as a deliverable (artifact_type='image') so it appears in the
    # Deliverables Gallery, Workspace Explorer, and Mission Outputs view.
    #
    # An agent writes an HTML page into the workspace (a chart, a diagram, a
    # page it composed), calls this tool, and gets back the PNG's path.

    # Hard cap on render time. Pages with no animation should be done in <2s.
    _RENDER_TIMEOUT_MS = 60_000
    # Cap viewport so an agent can't request a 32k×32k canvas and OOM the worker.
    _MAX_VIEWPORT_DIM = 4096

    def _file_url_blocked(self, url: str) -> bool:
        """F178: a file:// URL a rendered page may not load. That is anything
        outside this workspace (another workspace, /etc) or a protected name
        inside it (.ssh/, .canvas/ ...). Non-file URLs are not this gate's."""
        if not url.startswith("file:"):
            return False
        from urllib.parse import unquote, urlparse

        target = Path(unquote(urlparse(url).path)).resolve()
        try:
            target.relative_to(self.ws.root.resolve())
        except ValueError:
            return True
        return self.ws.is_sensitive_path(target)

    async def _gate_render_request(self, route) -> None:
        """F178 / SSRF guard: every request of a rendered page passes here,
        sub-resources and redirects included. Refuses protected/out-of-workspace
        file:// URLs, non-public http(s):// targets, and disallowed schemes.
        Fails closed on any unexpected error."""
        url = route.request.url
        try:
            blocked, _ = await is_render_request_blocked(url, self._file_url_blocked)
        except Exception:  # noqa: BLE001 — fail closed
            logger.exception("html_to_png gate error for %s in %s", url[:200], self.ws.workspace_id[:8])
            blocked = True
        if blocked:
            logger.warning("html_to_png refused %s in %s", url[:200], self.ws.workspace_id[:8])
            await route.abort()
        else:
            await route.continue_()

    async def html_to_png(
        self,
        url: str,
        viewport_w: int,
        viewport_h: int,
        output_path: str,
        wait_for: str = "[data-render-ready='true']",
        full_page: bool = False,
    ) -> Dict[str, Any]:
        """Render an HTML page to a PNG file inside the workspace.

        Args:
            url: Absolute URL to render. Either ``file://`` (must resolve to a
                path inside this workspace) or ``http(s)://``. Anything else is
                rejected.
            viewport_w / viewport_h: Browser viewport in pixels. Capped at
                ``_MAX_VIEWPORT_DIM`` per side.
            output_path: Workspace-relative path for the PNG. Parents are
                created. Must end in ``.png``.
            wait_for: CSS selector to await before screenshotting. Default
                matches the Automatos render protocol — pages set
                ``document.body[data-render-ready="true"]`` once fonts load
                and layout settles.
            full_page: When True, capture the entire scroll height instead of
                just the viewport. Default False — social cards are designed
                to the viewport so a viewport screenshot is what we want.

        Returns:
            On success::

                {
                    "success": True,
                    "file_path": "deliverables/charts/2026-04-29/revenue.png",
                    "file_size_bytes": 187432,
                    "w": 1080, "h": 1350,
                    "ms": 1842,
                    "url": "<the input url>",
                }

            On failure, ``{"success": False, "error": "..."}`` — caller
            (worker HTTP handler) translates to a 4xx response.
        """
        # ── Validate output path ──────────────────────────────────────
        if not output_path or not output_path.lower().endswith(".png"):
            return {"success": False, "error": "output_path must end in .png"}

        try:
            safe_output = self.ws.resolve_safe_path(output_path)
        except SecurityError as e:
            return {"success": False, "error": f"Invalid output_path: {e}"}

        # ── Validate viewport ─────────────────────────────────────────
        if viewport_w <= 0 or viewport_h <= 0:
            return {"success": False, "error": "viewport dimensions must be positive"}
        if viewport_w > self._MAX_VIEWPORT_DIM or viewport_h > self._MAX_VIEWPORT_DIM:
            return {
                "success": False,
                "error": (
                    f"viewport exceeds max dimension {self._MAX_VIEWPORT_DIM}px "
                    f"(got {viewport_w}×{viewport_h})"
                ),
            }

        # ── Validate URL scheme & SSRF ───────────────────────────────
        if url.startswith("file://"):
            # Strip query string and fragment before resolving as a filesystem
            # path — Playwright handles ?params correctly.
            from urllib.parse import urlparse
            parsed = urlparse(url)
            file_path_clean = parsed.path
            try:
                resolved_target = Path(file_path_clean).resolve()
                # Containment check: the target file must live inside this
                # workspace's root (so an agent cannot screenshot, say,
                # /etc/passwd via file:///etc/passwd).
                ws_root = self.ws.root.resolve()
                resolved_target.relative_to(ws_root)
            except (ValueError, OSError) as e:
                return {
                    "success": False,
                    "error": f"file:// URL must point inside the workspace: {e}",
                }
            # F178: nor may it render a credential or the workspace's metadata
            # into a PNG, which would then be an ordinary, downloadable file.
            if self.ws.is_sensitive_path(resolved_target):
                return {"success": False, "error": "file:// URL must not point at a protected file"}
            if not resolved_target.exists():
                return {
                    "success": False,
                    "error": f"file:// target does not exist: {file_path_clean}",
                }
        elif url.startswith(("http://", "https://")):
            ok, reason = await asyncio.to_thread(validate_http_url, url)
            if not ok:
                return {"success": False, "error": f"Blocked URL: {reason}"}
        else:
            return {
                "success": False,
                "error": "url must be file://, http://, or https://",
            }

        # ── Render ────────────────────────────────────────────────────
        try:
            from playwright.async_api import async_playwright, TimeoutError as PWTimeout
        except ImportError:
            return {
                "success": False,
                "error": "playwright not installed in worker — check requirements.txt",
            }

        start = time.monotonic()
        safe_output.parent.mkdir(parents=True, exist_ok=True)

        try:
            async with async_playwright() as pw:
                # `--no-sandbox` because the worker container runs as a non-root
                # user without the kernel capabilities Chromium's sandbox needs.
                # Acceptable here: we already validated URL containment, and
                # the worker is itself the sandbox boundary.
                browser = await pw.chromium.launch(
                    args=[
                        "--no-sandbox",
                        "--disable-dev-shm-usage",
                        "--allow-file-access-from-files",
                    ],
                )
                try:
                    context = await browser.new_context(
                        viewport={"width": int(viewport_w), "height": int(viewport_h)},
                        device_scale_factor=1,
                    )
                    # F178: the page, its frames and their loads all pass the gate.
                    await context.route("**/*", self._gate_render_request)
                    page = await context.new_page()
                    try:
                        await page.goto(url, wait_until="load", timeout=self._RENDER_TIMEOUT_MS)
                        if wait_for:
                            await page.wait_for_selector(
                                wait_for, timeout=self._RENDER_TIMEOUT_MS
                            )
                        await page.screenshot(
                            path=str(safe_output),
                            type="png",
                            full_page=bool(full_page),
                            omit_background=False,
                        )
                    finally:
                        await context.close()
                finally:
                    await browser.close()
        except PWTimeout as e:
            return {
                "success": False,
                "error": f"render timed out waiting for '{wait_for}': {e}",
            }
        except Exception as e:
            logger.error(
                "html_to_png failed in %s: %s", self.ws.workspace_id[:8], e,
                exc_info=True,
            )
            return {"success": False, "error": f"render error: {e}"}

        elapsed_ms = int((time.monotonic() - start) * 1000)

        try:
            file_size = safe_output.stat().st_size
        except OSError:
            file_size = 0

        rel_path = str(safe_output.relative_to(self.ws.root))

        logger.info(
            "html_to_png ok ws=%s path=%s %dx%d %dms %dB",
            self.ws.workspace_id[:8], rel_path,
            viewport_w, viewport_h, elapsed_ms, file_size,
        )

        return {
            "success": True,
            "file_path": rel_path,
            "file_size_bytes": file_size,
            "w": int(viewport_w),
            "h": int(viewport_h),
            "ms": elapsed_ms,
            "url": url,
        }

    # =========================================================================
    # High-level task steps (called by worker main)
    # =========================================================================

    async def execute_step(self, step: Dict[str, Any]) -> Dict[str, Any]:
        """Execute a single task step. Dispatches to the right method."""
        action = step.get("action", "")

        if action == "execute_command" or action == "shell":
            return await self.execute_command(
                command=step.get("command", ""),
                timeout=step.get("timeout", DEFAULT_TIMEOUT),
                cwd=step.get("cwd"),
            )

        elif action == "git_clone":
            return await self._git_clone(
                repo_url=step["repo"],
                branch=step.get("branch"),
                shallow=step.get("shallow", True),
            )

        elif action == "git_pull":
            return await self._git_pull(
                repo_name=step.get("repo_name", ""),
                branch=step.get("branch"),
            )

        elif action == "read_file":
            return await self.read_file(step["path"])

        elif action == "write_file":
            return await self.write_file(step["path"], step["content"])

        elif action == "list_directory":
            return await self.list_directory(step.get("path", "."))

        elif action == "create_directory":
            return await self.create_directory(step["path"])

        else:
            return {"error": f"Unknown action: {action}"}

    # =========================================================================
    # Git operations (high-level)
    # =========================================================================

    # Branch name pattern — alphanumeric + . / _ - only, no leading dash.
    _BRANCH_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._/\-]{0,254}$")

    async def _git_clone(
        self,
        repo_url: str,
        branch: Optional[str] = None,
        shallow: bool = True,
    ) -> Dict[str, Any]:
        """Clone a repo into the workspace repos/ directory. Uses cache if exists.

        PRD-70 FIX-01: Validates branch name and uses ``--`` separator to
        prevent argument injection in the worker container.
        """
        # PRD-70 FIX-01: Validate branch to prevent --upload-pack injection
        if branch:
            if branch.startswith("-") or not self._BRANCH_RE.match(branch):
                return {
                    "exit_code": 1,
                    "stdout": "",
                    "stderr": f"Invalid branch name: {branch}",
                }

        # Extract repo name from URL
        repo_name = repo_url.rstrip("/").split("/")[-1]
        if repo_name.endswith(".git"):
            repo_name = repo_name[:-4]

        repo_path = self.ws.get_repo_path(repo_name)

        if repo_path.exists():
            # Already cloned — do git pull instead
            logger.info("Repo %s already cached, pulling updates", repo_name)
            return await self._git_pull(repo_name, branch, repo_url)

        if self.uses_sandbox():
            # Through the worker's mirror; a full clone (see sandbox_git).
            result = await SandboxGit(self.ws, self._sandbox_client).clone(repo_url, branch, repo_path.name)
        else:
            result = await clone_on_worker(
                self.ws, self.execute_command, repo_url, branch, shallow, repo_path.name,
            )

        if result.get("exit_code") == 0:
            # Update workspace metadata
            repos = self.ws.list_repos()
            self.ws.update_metadata(repos_cached=repos)
            result["repo_path"] = str(repo_path.relative_to(self.ws.root))
            result["cached"] = False

        return result

    async def _git_pull(
        self,
        repo_name: str,
        branch: Optional[str] = None,
        repo_url: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Pull latest changes for a cached repo; ``repo_url`` is given when a clone step found it cached."""
        repo_path = self.ws.get_repo_path(repo_name)
        if not repo_path.exists():
            return {"error": f"Repo not cached: {repo_name}. Clone it first."}

        if self.uses_sandbox():
            result = await SandboxGit(self.ws, self._sandbox_client).pull(f"repos/{repo_path.name}", branch, repo_url)
        else:
            result = await pull_on_worker(
                self.ws, self.execute_command, repo_path.name, branch, repo_url, self._build_sandboxed_env(),
            )
        result["repo_path"] = str(repo_path.relative_to(self.ws.root))
        result["cached"] = True
        return result

    # =========================================================================
    # Command validation
    # =========================================================================

    def _try_handle_cd(
        self, command: str, cwd: Optional[str]
    ) -> Optional[Dict[str, Any]]:
        """Intercept `cd <path>` so we can track working directory across calls.

        `cd` is a shell builtin, not a binary — subprocessing it fails with
        [Errno 2]. And even if we used shell mode, a fresh subprocess per
        request resets CWD anyway. Instead the interactive terminal passes
        its current cwd on every request; we validate the requested target
        here, resolve it relative to the workspace root, and return the new
        relative path as stdout so the client can adopt it.

        Returns:
            - None if this isn't a `cd` command (caller falls through to
              normal subprocess execution).
            - A result dict (exit_code, stdout, stderr) if we handled it.
        """
        stripped = command.strip()

        # Only intercept simple `cd` invocations — compound commands like
        # `cd foo && ls` should keep going through the shell path.
        if any(op in stripped for op in ("|", "&&", "||", ";", ">", "<")):
            return None

        try:
            tokens = shlex.split(stripped)
        except ValueError:
            return None

        if not tokens or tokens[0] != "cd":
            return None

        # cd / cd ~ / cd / → workspace root
        if len(tokens) == 1 or tokens[1] in ("~", "/"):
            return {"exit_code": 0, "stdout": ".", "stderr": "", "duration_ms": 0}

        if len(tokens) > 2:
            return {
                "exit_code": 1,
                "stdout": "",
                "stderr": "cd: too many arguments",
                "duration_ms": 0,
            }

        target = tokens[1]

        # Combine with current cwd for relative paths. Absolute paths are
        # treated as absolute *within* the workspace (leading slash stripped).
        if target.startswith("/"):
            combined = target.lstrip("/")
        else:
            base = (cwd or ".").strip()
            if base in ("", "."):
                combined = target
            else:
                combined = f"{base.rstrip('/')}/{target}"

        # Normalize (strips `..` segments etc) before handing to the safe
        # path resolver. The resolver itself re-validates containment.
        try:
            resolved = self.ws.resolve_safe_path(combined)
        except SecurityError as e:
            return {
                "exit_code": 1,
                "stdout": "",
                "stderr": f"cd: {e}",
                "duration_ms": 0,
            }

        if not resolved.exists():
            return {
                "exit_code": 1,
                "stdout": "",
                "stderr": f"cd: no such file or directory: {target}",
                "duration_ms": 0,
            }
        if not resolved.is_dir():
            return {
                "exit_code": 1,
                "stdout": "",
                "stderr": f"cd: not a directory: {target}",
                "duration_ms": 0,
            }

        # Return the relative path from workspace root. Client stores this
        # as its new cwd and sends it back on subsequent requests. Using
        # relative keeps the existing resolve_safe_path security invariant
        # (absolute paths are rejected) intact.
        rel = resolved.relative_to(self.ws.root.resolve())
        rel_str = str(rel) if str(rel) != "." else "."

        return {"exit_code": 0, "stdout": rel_str, "stderr": "", "duration_ms": 0}

    @staticmethod
    def _split_command_segments(command: str) -> list[str]:
        """Split ``command`` on unquoted separators (``&&``, ``||``, ``;``, ``|``, standalone ``&``)
        while preserving quoted arguments and fd redirects like ``2>&1``."""
        segments: list[str] = []
        buf: list[str] = []
        quote: Optional[str] = None
        i, n = 0, len(command)
        while i < n:
            ch = command[i]
            if quote is not None:
                buf.append(ch)
                if ch == "\\" and quote == '"' and i + 1 < n:
                    i += 1
                    buf.append(command[i])
                elif ch == quote:
                    quote = None
                i += 1
                continue
            if ch == "\\" and i + 1 < n:
                buf.extend((ch, command[i + 1]))
                i += 2
                continue
            if ch in ("'", '"'):
                quote = ch
                buf.append(ch)
                i += 1
                continue
            sep_len = 2 if command[i:i + 2] in ("&&", "||") else (1 if ch in (";", "|") else 0)
            if not sep_len and ch == "&":
                prev_ch = command[i - 1] if i > 0 else ""
                next_ch = command[i + 1] if i + 1 < n else ""
                sep_len = 1 if prev_ch not in ("<", ">", "&") and next_ch not in (">", "&") else 0
            if sep_len:
                segments.append("".join(buf))
                buf = []
                i += sep_len
                continue
            buf.append(ch)
            i += 1
        segments.append("".join(buf))
        return segments

    def _validate_command(self, command: str) -> Optional[str]:
        """Validate command against whitelist and blocked patterns.

        Returns None if valid, error message string if blocked.
        """
        if not command or not command.strip():
            return "Empty command"

        # Check blocked patterns first (highest priority)
        for pattern in BLOCKED_RE:
            if pattern.search(command):
                return f"Command blocked by security policy: matches pattern '{pattern.pattern}'"

        # Extract the first binary from each unquoted command segment.
        segments = self._split_command_segments(command)
        for segment in segments:
            segment = segment.strip()
            if not segment:
                continue

            # Handle env var prefix (e.g., "FOO=bar python script.py")
            parts = segment.split()
            binary = None
            for part in parts:
                if "=" in part and not part.startswith("-"):
                    continue  # Skip env var assignments
                binary = part
                break

            if binary is None:
                continue

            # Reject binaries specified with path separators or relative paths
            # (e.g., /usr/bin/python, ./malicious, ../escape)
            if "/" in binary or "\\" in binary or binary.startswith("."):
                return (
                    f"Path-based binary '{binary}' not allowed. "
                    f"Use plain binary names only (e.g., 'python', not '/usr/bin/python')."
                )

            binary_name = binary

            if binary_name not in ALLOWED_COMMANDS:
                return (
                    f"Command '{binary_name}' not in whitelist. "
                    f"Allowed: {', '.join(sorted(ALLOWED_COMMANDS))}"
                )

        return None

    # =========================================================================
    # Environment sandboxing
    # =========================================================================

    def _build_sandboxed_env(self, extras: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        """Build a stripped-down environment for subprocess execution.

        Only includes essential vars. Removes any sensitive host env vars.
        """
        ssh_dir = self.ws.root / ".ssh"
        known_hosts = self.ws.ensure_ssh_known_hosts_path()
        env = {
            # Minimal PATH — only standard locations
            "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            # Workspace identity
            "WORKSPACE_ID": self.ws.workspace_id,
            "HOME": str(self.ws.root),
            # Git config location
            "GIT_CONFIG_GLOBAL": str(self.ws.root / ".gitconfig"),
            # SSH config (TOFU host-key verification)
            "GIT_SSH_COMMAND": (
                f"ssh -F {ssh_dir / 'config'} "
                f"-i {ssh_dir / 'id_ed25519'} "
                f"-o StrictHostKeyChecking=accept-new "
                f"-o UserKnownHostsFile={known_hosts}"
            ),
            # Locale
            "LANG": "en_US.UTF-8",
            "LC_ALL": "en_US.UTF-8",
            # Python
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUNBUFFERED": "1",
            # Node
            "NODE_ENV": "test",
            "npm_config_cache": str(self.ws.root / ".npm_cache"),
        }

        # Add any task-specific extras
        if extras:
            env.update(extras)

        return env
