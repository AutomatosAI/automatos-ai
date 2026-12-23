"""Runtime context shared across all Click subcommands."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional

import httpx

from automatos_cli.client import McpClient
from automatos_cli.config import ResolvedConnection, resolve_connection
from automatos_cli.output import OutputMode


@dataclass
class AppContext:
    """Resolved global CLI options and optional test overrides."""

    output_mode: OutputMode
    url: Optional[str] = None
    profile: Optional[str] = None
    timeout: Optional[float] = None
    allow_insecure_http: bool = False
    verbose: bool = False
    config_path: Optional[Path] = None
    env: Optional[Mapping[str, str]] = None
    transport: Optional[httpx.BaseTransport] = None
    active_secret: Optional[str] = None

    def resolve(
        self, *, default_timeout: float = 30.0, min_env_timeout: Optional[float] = None,
    ) -> ResolvedConnection:
        conn = resolve_connection(
            url_flag=self.url,
            profile_flag=self.profile,
            timeout_flag=self.timeout,
            allow_insecure_http_flag=self.allow_insecure_http,
            default_timeout=default_timeout,
            min_env_timeout=min_env_timeout,
            config_path=self.config_path,
            env=self.env,
        )
        self.active_secret = conn.api_key
        return conn

    def make_client(
        self, *, default_timeout: float = 30.0, min_env_timeout: Optional[float] = None,
    ) -> McpClient:
        conn = self.resolve(default_timeout=default_timeout, min_env_timeout=min_env_timeout)
        return McpClient(
            conn.url,
            conn.api_key,
            timeout=conn.timeout,
            allow_insecure_http=conn.allow_insecure_http,
            verbose=self.verbose,
            transport=self.transport,
        )


__all__ = ["AppContext"]
