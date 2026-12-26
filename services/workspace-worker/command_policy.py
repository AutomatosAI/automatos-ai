"""The command policy for workspace commands (PRD-56): which binaries may run and
which patterns are always refused. ``WorkspaceToolExecutor._validate_command``
applies it to every command, on the worker host and in a sandbox runner alike.
Moved unchanged out of ``executor.py``.
"""

from __future__ import annotations

import re

# =============================================================================
# Command whitelist — only these binaries can execute
# =============================================================================

ALLOWED_COMMANDS: set[str] = {
    # Shell builtins / interpreters
    "sh", "bash",
    "cd", "pwd", "export", "source", "test", "true", "false",

    # Version control
    "git",

    # Python ecosystem
    "python", "python3", "pip", "pip3", "uv",
    "pytest", "ruff", "black", "mypy", "isort", "flake8",
    "coverage", "tox", "python3.12",

    # Node.js ecosystem
    "node", "npm", "npx", "pnpm", "yarn",
    "vitest", "jest", "tsc", "eslint", "prettier",

    # General tools
    "ls", "cat", "grep", "egrep", "fgrep", "rg",
    "find", "tree", "wc", "sort", "uniq", "cut", "tr",
    "head", "tail", "diff", "patch", "jq", "sed", "awk",
    "xargs", "tee", "less", "more",
    "curl", "wget",
    "make", "cmake",
    "tar", "gzip", "gunzip", "zip", "unzip", "bzip2",
    "touch", "mkdir", "cp", "mv", "rm", "ln", "chmod",
    "echo", "printf", "env", "which", "whoami", "id",
    "date", "basename", "dirname", "realpath", "readlink",
    "stat", "file", "du", "df",
    "ps", "kill", "sleep", "timeout",
    "clear", "reset",

    # Language runtimes (polyglot repos)
    "cargo", "go", "ruby", "java", "javac", "mvn", "gradle",
    "rustc", "gcc", "g++",

    # Docker (read-only inspection, not container escape)
    "docker-compose",
}

# Patterns that are ALWAYS blocked, even if the binary is whitelisted
BLOCKED_PATTERNS: list[str] = [
    r"rm\s+-rf\s+/\s*$",        # rm -rf /
    r"rm\s+-rf\s+/[^w]",        # rm -rf /anything (but not /workspaces)
    r"\bsudo\b",                 # privilege escalation
    r"\bsu\s",                   # user switching
    r"\bchmod\s+777\b",          # dangerous permissions
    r"\bkubectl\b",              # k8s access
    r">\s*/dev/",                # device access
    r"\bmkfs\b",                 # filesystem formatting
    r"\bdd\s+if=",              # raw disk operations
    r"\biptables\b",            # firewall manipulation
    r"\bsystemctl\b",           # service management
    r"\bpasswd\b",              # password changes
    r"\buseradd\b",             # user creation
    r"\buserdel\b",             # user deletion
    r"\bmount\b",               # filesystem mounting
    r"\bumount\b",              # filesystem unmounting
    r"`",                        # backtick command substitution
    r"\$\(",                     # $(...) command substitution
    r"[<>]\(",                   # <(...) / >(...) process substitution
    r"\n",                       # embedded newlines
]

# Compiled blocked patterns for performance
BLOCKED_RE = [re.compile(p) for p in BLOCKED_PATTERNS]
