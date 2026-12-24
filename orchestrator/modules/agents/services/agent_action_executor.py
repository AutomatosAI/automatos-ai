"""
Agent Action Executor
=====================

Runs the shell commands agents ask for (the ``execute_command`` tool). Agents' file tools do not
come here: they go to the workspace worker (``modules/tools/execution/exec_file_ops.py``).

Security features:
- Commands run in the workspace directory, and their paths stay inside it
- Command whitelisting
- Every command logged with its outcome
"""

import os
import shlex
import subprocess
import logging
from typing import Dict, Any, List, Optional, Tuple
from pathlib import Path
import tempfile
import re

logger = logging.getLogger(__name__)


class SecurityError(Exception):
    """Raised when a security violation is detected"""
    pass


class ActionExecutor:
    """
    Runs an agent's whitelisted commands in its workspace directory, with security controls
    """
    
    # Define safe commands that agents can execute
    # NOTE: Intentionally restrictive — no interpreters (python, curl, wget, docker)
    # that could be used for arbitrary code execution or data exfiltration.
    SAFE_COMMANDS = {
        # File operations (read-only)
        'ls', 'cat', 'head', 'tail', 'grep', 'wc', 'file', 'stat',
        # System info (read-only)
        'pwd', 'whoami', 'date', 'echo', 'which',
        # Text processing (read-only)
        'cut', 'sort', 'uniq', 'tr',
    }

    # Fixed system directories from which allowlisted executables may be resolved
    TRUSTED_BIN_DIRS = ("/usr/bin", "/bin")

    # Shell metacharacters that enable command chaining/injection
    SHELL_METACHARACTERS = set(';|&$`><(){}\n\r\x00')

    # Long flags that read/write files, dereference symlinks, or execute programs
    BLOCKED_LONG_FLAGS = frozenset({
        "--output",
        "--file",
        "--files-from",
        "--files0-from",
        "--exclude-from",
        "--magic-file",
        "--random-source",
        "--temporary-directory",
        "--compress-program",
        "--reference",
        "--set",
        "--compile",
        "--dereference",
        "--dereference-recursive",
        "--dereference-command-line",
        "--dereference-command-line-symlink-to-dir",
    })

    # Per-command short flags that read/write files, dereference symlinks, or alter state
    BLOCKED_SHORT_FLAGS = {
        "sort": frozenset({"o", "T"}),
        "grep": frozenset({"f", "R"}),
        "file": frozenset({"f", "m", "L", "C"}),
        "date": frozenset({"f", "r", "s"}),
        "ls": frozenset({"L", "H"}),
        "stat": frozenset({"L"}),
    }

    # Dangerous patterns to block
    DANGEROUS_PATTERNS = [
        r'rm\s+-rf\s+/',  # Prevent rm -rf /
        r':\(\)\{.*\}',    # Fork bomb
        r'>\s*/dev/sd',    # Direct disk write
        r'mkfs\.',         # Filesystem formatting
        r'dd\s+.*of=/dev', # Direct disk operations
    ]
    
    def __init__(self, workspace_root: Optional[str] = None):
        """
        Initialize the action executor
        
        Args:
            workspace_root: Root directory for agent operations (sandboxed)
        """
        if workspace_root:
            self.workspace_root = Path(workspace_root).resolve()
        else:
            # Create a temporary workspace
            self.workspace_root = Path(tempfile.mkdtemp(prefix="automatos_workspace_")).resolve()
        
        # Ensure workspace exists
        self.workspace_root.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Action executor initialized with workspace: {self.workspace_root}")
    
    def _audit_action(self, action: str, details: Dict[str, Any], result: Any, success: bool):
        """Log an action for audit purposes"""
        if success:
            logger.info(f"Action executed: {action} - {details}")
        else:
            logger.warning(f"Action failed: {action} - {details} - {result}")
    
    def _validate_path(self, path: str) -> Path:
        """
        Validate and resolve a path within the workspace

        Args:
            path: Path to validate

        Returns:
            Resolved safe path

        Raises:
            SecurityError: If path is outside workspace
        """
        # Resolve the path
        if os.path.isabs(path):
            resolved = Path(path).resolve()
        else:
            resolved = (self.workspace_root / path).resolve()

        # Check if it's within workspace
        try:
            resolved.relative_to(self.workspace_root)
        except ValueError:
            # Provide a clear, actionable error message
            raise SecurityError(
                f"SECURITY: Cannot access '{path}' - path is outside the workspace boundary. "
                f"The agent workspace is: {self.workspace_root}. "
                f"To access files outside the workspace, either:\n"
                f"  1. Use a relative path within the workspace, OR\n"
                f"  2. Copy the file into the workspace first, OR\n"
                f"  3. Configure AUTOMATOS_WORKSPACE environment variable to a different directory."
            )

        return resolved
    
    def _resolve_trusted_executable(self, command_name: str) -> str:
        """Resolve an allowlisted command strictly from fixed system directories."""
        for bin_dir in self.TRUSTED_BIN_DIRS:
            candidate = Path(bin_dir) / command_name
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return str(candidate)
        raise SecurityError(f"Command not found in trusted system directories: {command_name}")

    def _validate_long_flag(self, arg: str) -> None:
        """Reject blocked long flags (including GNU prefix abbreviations) and unsafe path values."""
        flag_name, has_eq, flag_val = arg.partition("=")
        if len(flag_name) > 2 and any(
            blocked.startswith(flag_name) for blocked in self.BLOCKED_LONG_FLAGS
        ):
            raise SecurityError(f"Flag is not allowed for security reasons: {flag_name}")
        if has_eq and flag_val and any(tok in flag_val for tok in ("/", "\\", "..")):
            self._validate_path(flag_val)

    def _validate_short_flag(self, base_command: str, arg: str) -> None:
        """Reject blocked short flags (including bundled/attached forms) and path-like flag values."""
        short_chars = arg[1:]
        blocked_short = self.BLOCKED_SHORT_FLAGS.get(base_command, frozenset())
        if any(ch in blocked_short for ch in short_chars):
            raise SecurityError(f"Flag is not allowed for '{base_command}': {arg}")
        if any(tok in short_chars for tok in ("/", "\\", "..")):
            raise SecurityError(f"Path-like value in flag is not allowed: {arg}")

    def _validate_flag_arg(self, base_command: str, arg: str) -> None:
        """Validate a single flag argument for the given allowlisted command."""
        if arg.startswith("--"):
            self._validate_long_flag(arg)
        else:
            self._validate_short_flag(base_command, arg)

    def _validate_command_args(self, base_command: str, args: List[str]) -> None:
        """Validate all command arguments, confining every non-flag argument to workspace_root."""
        end_of_options = False
        positional_count = 0
        for arg in args:
            if not end_of_options and arg == "--":
                end_of_options = True
                continue
            if not end_of_options and arg.startswith("-") and arg != "-":
                self._validate_flag_arg(base_command, arg)
                continue
            positional_count += 1
            if base_command == "uniq" and positional_count > 1:
                raise SecurityError("Output file argument is not allowed for 'uniq'")
            self._validate_path(arg)

    def _validate_command(self, command: str) -> List[str]:
        """
        Validate a shell command for safety and return the resolved argv list.

        Args:
            command: Command to validate

        Returns:
            Resolved argv list safe to pass to subprocess.run(..., shell=False)

        Raises:
            SecurityError: If command is dangerous or escapes workspace_root
        """
        if any(ch in command for ch in self.SHELL_METACHARACTERS):
            raise SecurityError("Shell metacharacters are not allowed in commands")

        for pattern in self.DANGEROUS_PATTERNS:
            if re.search(pattern, command):
                raise SecurityError("Dangerous command pattern detected")

        try:
            cmd_args = shlex.split(command)
        except ValueError as e:
            raise SecurityError(f"Invalid command syntax: {e}") from e

        if not cmd_args:
            raise ValueError("Empty command")

        base_command = cmd_args[0]
        if "/" in base_command or "\\" in base_command:
            raise SecurityError(f"Path-qualified executables are not allowed: {base_command}")

        if base_command not in self.SAFE_COMMANDS:
            raise SecurityError(f"Command not whitelisted: {base_command}")

        resolved_executable = self._resolve_trusted_executable(base_command)
        self._validate_command_args(base_command, cmd_args[1:])
        return [resolved_executable, *cmd_args[1:]]

    def execute_command(
        self,
        command: str,
        timeout: int = 30,
        capture_output: bool = True,
        shell: bool = False
    ) -> Tuple[bool, Dict[str, Any]]:
        """
        Execute a command in the workspace (no shell — prevents injection)

        Args:
            command: Command string (will be split into args list)
            timeout: Command timeout in seconds
            capture_output: Whether to capture output
            shell: Must be False (shell=True is blocked for security)

        Returns:
            Success status and result dictionary
        """
        try:
            if shell:
                raise SecurityError("shell=True is not allowed for security reasons")

            # Parse once and validate executable, flags, and workspace-confined paths
            cmd_args = self._validate_command(command)

            # Execute in workspace directory (no shell)
            result = subprocess.run(
                cmd_args,
                shell=False,
                cwd=str(self.workspace_root),
                capture_output=capture_output,
                text=True,
                timeout=timeout
            )
            
            output = {
                "stdout": result.stdout if capture_output else "",
                "stderr": result.stderr if capture_output else "",
                "returncode": result.returncode,
                "success": result.returncode == 0
            }
            
            self._audit_action(
                "execute_command", 
                {"command": command, "timeout": timeout},
                f"Return code: {result.returncode}",
                result.returncode == 0
            )
            
            return result.returncode == 0, output
            
        except subprocess.TimeoutExpired:
            error = f"Command timed out after {timeout} seconds"
            self._audit_action("execute_command", {"command": command, "timeout": timeout}, error, False)
            return False, {"error": error}
            
        except Exception as e:
            self._audit_action("execute_command", {"command": command}, str(e), False)
            return False, {"error": str(e)}


# Global instance for shared workspace
_action_executor = None

def get_action_executor() -> ActionExecutor:
    """Get or create the action executor singleton"""
    global _action_executor
    if _action_executor is None:
        # Use a persistent workspace in /tmp
        from config import config
        workspace = config.AUTOMATOS_WORKSPACE or "/tmp/automatos_workspace"
        _action_executor = ActionExecutor(workspace_root=workspace)
    return _action_executor
