"""RFC 7636 PKCE + RFC 8252 loopback listener for ``automatos auth login --user`` (PRD-309 Wave 4)."""
from __future__ import annotations

import base64
import hashlib
import hmac
import re
import secrets
import socket
import sys
import threading
import webbrowser
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Callable, Dict, Optional
from urllib.parse import parse_qs, quote, urlencode, urlparse

import httpx

from automatos_cli import __version__
from automatos_cli.config import redact_secret
from automatos_cli.errors import AuthError, CliError, ConfigError
from automatos_cli.rest_client import HumanApiClient, validate_relative_api_path
from automatos_cli.session import validate_session_token

CALLBACK_HOST = "127.0.0.1"
CALLBACK_PATH = "/callback"
DEFAULT_LOGIN_TIMEOUT_SECONDS = 180.0
_SAFE_ERR_RE = re.compile(r"[^A-Za-z0-9_.-]")
_SAFE_DEVICE_ID_RE = re.compile(r"^[A-Za-z0-9-]{1,128}$")


@dataclass(frozen=True)
class PkcePair:
    verifier: str
    challenge: str
    state: str


def generate_pkce_pair() -> PkcePair:
    """Generate a 64-byte RFC 7636 PKCE verifier, S256 challenge, and CSRF state."""
    verifier = secrets.token_urlsafe(64)
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    state = secrets.token_urlsafe(24)
    return PkcePair(verifier=verifier, challenge=challenge, state=state)


class _LoopbackCallbackServer:
    """Single-request HTTP listener bound strictly to ``127.0.0.1:0``."""

    def __init__(self, expected_state: str) -> None:
        self.expected_state = expected_state
        self.code: Optional[str] = None
        self.error: Optional[str] = None
        self._done = threading.Event()
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802 — BaseHTTPRequestHandler interface
                parsed = urlparse(self.path)
                if parsed.path != CALLBACK_PATH:
                    self.send_response(404)
                    self.end_headers()
                    return
                qs = parse_qs(parsed.query, keep_blank_values=False)
                err = (qs.get("error") or [None])[0]
                code = (qs.get("code") or [None])[0]
                state = (qs.get("state") or [None])[0]
                if err:
                    safe_err = _SAFE_ERR_RE.sub("", str(err))[:64] or "refused"
                    parent.error = f"Sign-in refused by server ({safe_err})."
                    status_code = 400
                    body = b"<html><body><h3>Sign-in cancelled or refused.</h3><p>You may close this tab.</p></body></html>"
                elif not code or not state or not hmac.compare_digest(state, parent.expected_state):
                    parent.error = "Invalid or mismatched OAuth callback state."
                    status_code = 400
                    body = b"<html><body><h3>Invalid callback state.</h3><p>Retry from your terminal.</p></body></html>"
                else:
                    parent.code = code
                    status_code = 200
                    body = b"<html><body><h3>Automatos CLI authorized.</h3><p>You may close this tab and return to your terminal.</p></body></html>"
                self.send_response(status_code)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                parent._done.set()

            def log_message(self, _fmt: str, *_args: object) -> None:
                return

        self._server = HTTPServer((CALLBACK_HOST, 0), Handler)
        self._server.timeout = 0.5
        self.port = int(self._server.server_address[1])
        self.redirect_uri = f"http://{CALLBACK_HOST}:{self.port}{CALLBACK_PATH}"
        self._thread = threading.Thread(target=self._serve, daemon=True)

    def _serve(self) -> None:
        while not self._done.is_set():
            self._server.handle_request()

    def start(self) -> None:
        self._thread.start()

    def wait(self, timeout: float) -> str:
        finished = self._done.wait(timeout=timeout)
        self.close()
        if not finished:
            raise AuthError("Timed out waiting for browser authorization. Run 'automatos auth login --user' again.")
        if self.error:
            raise AuthError(self.error)
        if not self.code:
            raise AuthError("Browser callback did not return an authorization code.")
        return self.code

    def close(self) -> None:
        self._done.set()
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=1.5)
        try:
            self._server.server_close()
        except OSError:
            pass


def build_authorize_url(base_url: str, authorize_page: str, pkce: PkcePair, redirect_uri: str) -> str:
    page = validate_relative_api_path(authorize_page)
    qs = urlencode(
        {
            "code_challenge": pkce.challenge,
            "code_challenge_method": "S256",
            "redirect_uri": redirect_uri,
            "state": pkce.state,
        }
    )
    return f"{base_url.rstrip('/')}{page}?{qs}"


def _run_oidc_broker_exchange(
    client: HumanApiClient,
    cfg: Dict[str, Any],
    *,
    login_timeout: float,
    open_browser: bool,
    browser_opener: Optional[Callable[[str], bool]],
) -> Dict[str, Any]:
    pkce = generate_pkce_pair()
    listener = _LoopbackCallbackServer(pkce.state)
    listener.start()
    try:
        auth_url = build_authorize_url(
            client.base_url, str(cfg.get("authorize_page") or "/sign-in/cli"), pkce, listener.redirect_uri
        )
        sys.stderr.write(f"Open this URL in your browser to authorize Automatos CLI:\n  {auth_url}\n")
        if open_browser:
            (browser_opener or webbrowser.open)(auth_url)
        code = listener.wait(login_timeout)
    finally:
        listener.close()

    exchange_path = validate_relative_api_path(str(cfg.get("exchange_path") or "/api/v1/auth/cli/exchange"))
    return client.request_json(
        "POST",
        exchange_path,
        json_body={
            "code": code,
            "code_verifier": pkce.verifier,
            "redirect_uri": listener.redirect_uri,
        },
    )


def _best_effort_revoke_device(authed: HumanApiClient, device_id: Optional[str]) -> None:
    if not (isinstance(device_id, str) and _SAFE_DEVICE_ID_RE.fullmatch(device_id)):
        return
    try:
        authed.request_json("DELETE", f"/api/v1/mobile/devices/{quote(device_id, safe='')}")
    except Exception:  # noqa: BLE001 — cleanup must never mask the primary login error
        pass


def _resolve_pairing_code(
    cfg: Dict[str, Any],
    pairing_code: Optional[str],
    pairing_code_provider: Optional[Callable[[], str]],
) -> str:
    raw_code = (pairing_code or "").strip()
    if not raw_code and pairing_code_provider is not None:
        raw_code = (pairing_code_provider() or "").strip()
    if not raw_code:
        msg = str(cfg.get("message") or "This local install requires a paired device token.")
        raise ConfigError(
            f"{msg} Mint a code with 'mint_pairing_code.py' (or Settings -> Phones & devices) "
            "and re-run with --pairing-code <CODE>."
        )
    return raw_code


def _pair_device_with_code(client: HumanApiClient, raw_code: str) -> Dict[str, Any]:
    host = re.sub(r"[^A-Za-z0-9._-]", "", socket.gethostname() or "local")[:48] or "local"
    install_id = f"cli-{secrets.token_hex(12)}"
    try:
        paired = client.request_json(
            "POST",
            "/api/v1/mobile/pair",
            json_body={
                "code": raw_code,
                "name": f"automatos-cli ({host})"[:120],
                "platform": "web",
                "app_version": __version__[:32],
                "install_id": install_id,
            },
        )
    except CliError as exc:
        raise type(exc)(redact_secret(str(exc), raw_code)) from None
    if not isinstance(paired, dict):
        raise AuthError("Server returned an invalid pairing response.")
    return paired


def _run_local_paired_exchange(
    client: HumanApiClient,
    cfg: Dict[str, Any],
    *,
    pairing_code: Optional[str],
    pairing_code_provider: Optional[Callable[[], str]],
    on_secret: Optional[Callable[[str], None]],
    timeout: float,
    allow_insecure_http: bool,
    verbose: bool,
    transport: Optional[httpx.BaseTransport],
) -> Dict[str, Any]:
    whoami_path = validate_relative_api_path(str(cfg.get("whoami_path") or "/api/v1/auth/cli/whoami"))
    raw_code = _resolve_pairing_code(cfg, pairing_code, pairing_code_provider)
    if on_secret is not None:
        on_secret(raw_code)
    paired = _pair_device_with_code(client, raw_code)
    raw_token = str(paired.get("token") or "").strip()
    if not raw_token:
        raise AuthError("Server did not return a paired device token.")
    if on_secret is not None:
        on_secret(raw_token)
    token = validate_session_token(raw_token)
    workspace_id = paired["workspace_id"].strip() or None if isinstance(paired.get("workspace_id"), str) else None
    device_id = paired["device_id"].strip() or None if isinstance(paired.get("device_id"), str) else None
    with HumanApiClient(
        client.base_url, token, workspace_id=workspace_id, timeout=timeout,
        allow_insecure_http=allow_insecure_http, verbose=verbose, transport=transport,
    ) as authed:
        try:
            who = authed.request_json("GET", whoami_path)
            if not isinstance(who, dict):
                raise AuthError("Server returned an invalid identity response from whoami.")
        except Exception:
            _best_effort_revoke_device(authed, device_id)
            raise
    return {
        "mode": "local_paired",
        "session_token": token,
        "device_id": device_id,
        "workspace_id": workspace_id or who.get("workspace_id"),
        "whoami": who,
    }


def run_brokered_pkce_login(
    base_url: str,
    *,
    timeout: float = 30.0,
    login_timeout: float = DEFAULT_LOGIN_TIMEOUT_SECONDS,
    allow_insecure_http: bool = False,
    open_browser: bool = True,
    verbose: bool = False,
    transport: Optional[httpx.BaseTransport] = None,
    browser_opener: Optional[Callable[[str], bool]] = None,
    pairing_code: Optional[str] = None,
    pairing_code_provider: Optional[Callable[[], str]] = None,
    on_secret: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Run edition discovery and execute Automatos-brokered PKCE sign-in (or local operator/paired flow)."""
    with HumanApiClient(
        base_url, timeout=timeout, allow_insecure_http=allow_insecure_http, verbose=verbose, transport=transport,
    ) as client:
        cfg = client.request_json("GET", "/api/v1/auth/cli/config")
        mode = str(cfg.get("mode") or "unsupported_edition")
        if not cfg.get("supported"):
            raise ConfigError(str(cfg.get("message") or f"Human CLI login is not supported for mode '{mode}'."))
        if pairing_code is not None and mode != "local_paired":
            raise ConfigError(
                f"--pairing-code is only valid on LOCAL_REMOTE_ACCESS=paired installs (server reported mode '{mode}')."
            )
        if mode == "local_operator":
            whoami_path = validate_relative_api_path(str(cfg.get("whoami_path") or "/api/v1/auth/cli/whoami"))
            return {"mode": mode, "session_token": "", "whoami": client.request_json("GET", whoami_path)}
        if mode == "local_paired":
            return _run_local_paired_exchange(
                client, cfg, pairing_code=pairing_code, pairing_code_provider=pairing_code_provider,
                on_secret=on_secret, timeout=timeout, allow_insecure_http=allow_insecure_http,
                verbose=verbose, transport=transport,
            )
        if mode != "oidc_broker":
            raise ConfigError(f"Unsupported CLI auth mode '{mode}'.")
        exchanged = _run_oidc_broker_exchange(
            client, cfg, login_timeout=login_timeout, open_browser=open_browser, browser_opener=browser_opener,
        )
        return {"mode": mode, **exchanged}
