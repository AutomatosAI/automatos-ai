"""
Composio SDK Client (PRD-36)
============================

Wrapper around the Composio SDK for unified tool integration.

Features:
- Hosted OAuth authentication flow
- App discovery and action listing
- Webhook trigger subscription
"""

import copy
import logging
import threading
import time
from importlib.util import find_spec
from typing import List, Optional, Dict, Any, Tuple

from config import config
from core.composio import lookup_cache
from core.composio.auth_config_lookup import every_toolkit_account, newest_enabled, toolkit_accounts, toolkit_auth_configs
from core.composio.auth_schemes import custom_auth_fallback_scheme
from core.composio.catalog_fetch import MAX_PAGES, CatalogFetchError, fetch_pages
from core.composio.catalog_records import TriggerMap, bulk_actions_from_items, toolkit_app_record, triggers_by_toolkit
from core.composio.deny_list import composio_action_denial, denied_result
from core.composio.key_rejection import ComposioAuthError, raise_if_sdk_rejected_key
from core.composio.toolkit_auth import catalogued_auth_schemes

logger = logging.getLogger(__name__)

# Lazy imports for Composio SDK (may not be installed in all environments)
_composio = None
_composio_toolset = None

# F105: Composio lookups run on several threads at once (core.composio.off_loop),
# so the client and its SDK handles are each built by one of them.
_client_lock = threading.Lock()
_sdk_init_lock = threading.Lock()


def _get_composio():
    """Lazy import of Composio SDK."""
    global _composio
    if _composio is None:
        try:
            from composio import Composio
            _composio = Composio
        except ImportError:
            logger.warning("composio-core not installed. Install with: pip install composio-core composio-openai")
            raise ImportError("Composio SDK not available. Please install composio-core and composio-openai.")
    return _composio


def _get_composio_openai_provider():
    """Lazy import of OpenAI Provider."""
    global _composio_toolset
    if _composio_toolset is None:
        try:
            from composio_openai import OpenAIProvider
            _composio_toolset = OpenAIProvider
        except ImportError:
            logger.warning("composio-openai not installed. Install with: pip install composio-openai")
            raise ImportError("Composio OpenAI SDK not available. Please install composio-openai.")
    return _composio_toolset


class ComposioClient:
    """
    Composio SDK wrapper using Hosted Auth.
    
    This client provides:
    - Entity management (map workspace_id to Composio entities)
    - OAuth connection initiation via Hosted Auth
    - App and action discovery
    - Trigger subscription
    
    Usage:
        client = ComposioClient()
        
        # Initiate hosted-auth connection (returns dict with redirect_url +
        # the auth_config_id/scheme actually used — persist these against the
        # workspace's connection row so reconnects reuse the same scheme).
        result = client.initiate_connection(
            entity_id="workspace_123",
            app="GITHUB",
        )
        redirect_url = result["redirect_url"]
    """
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize Composio client.
        
        Args:
            api_key: Composio API key. If not provided, uses COMPOSIO_API_KEY env var.
        """
        self.api_key = api_key or config.COMPOSIO_API_KEY
        if not self.api_key:
            logger.warning("COMPOSIO_API_KEY/COMPOSIO_KEY not set. Composio integration will not work.")
        
        self._composio = None
        self._composio_once = None  # PRD-251 D8: the handle that never re-sends a call
        self._toolset = None
        # PERFORMANCE: Cache auth_config_id resolution to avoid repeated API calls.
        # Entries are (auth_config_id | None, stored_at). A miss is cached only
        # briefly: on 2026-09-17 a miss cached with no expiry outlived the config
        # the connect flow created seconds later, so every "pending → active"
        # check short-circuited without calling Composio and connected apps
        # stayed on "Connect" until the process restarted.
        self._auth_config_cache: Dict[str, Tuple[Optional[str], float]] = {}
        self._auth_config_cache_ttl = 3600  # 1 hour TTL for a resolved id
        self._auth_config_miss_ttl = 30  # seconds — a miss must not outlive a create
        # PERFORMANCE: Cache all action schemas per app for exact-name lookups.
        # Bypasses SDK semantic search (which returns alphabetical, not semantic).
        self._schema_cache: Dict[str, Dict[str, Dict[str, Any]]] = {}  # {APP: {ACTION_NAME: schema}}
        self._schema_cache_ts: Dict[str, float] = {}
        self._schema_cache_ttl = 3600
    
    @property
    def composio(self):
        """Lazy-load Composio client. Inside a Socials publisher call it is the handle
        with the SDK's re-send off (``_send_once_handle``, PRD-251 D8)."""
        from core.composio.upload_spec import is_publisher_call

        if is_publisher_call():
            return self._send_once_handle()
        if self._composio is None and self.api_key:
            with _sdk_init_lock:
                if self._composio is None:
                    Composio = _get_composio()
                    # Pin toolkit versions to "latest" so manual tools.execute() calls
                    # (e.g. bug-report Jira widget) don't error on the SDK's version check.
                    # Note: Composio SDK sends telemetry to telemetry.composio.dev for usage tracking,
                    # billing, and service monitoring. This is part of their service model.
                    self._composio = Composio(
                        api_key=self.api_key,
                        # "latest" is rejected for manual tools.execute() calls — see
                        # docs/SHOPIFY/COMPOSIO-SHOPIFY-SETUP.md gotcha #1. Pin shopify
                        # to the version we've tested PRD-009 sync against; other
                        # toolkits stay on "latest" via the default key.
                        toolkit_versions={"default": "latest", "shopify": "20260414_00"},
                    )
        return self._composio

    def _send_once_handle(self):
        """The Composio handle with the SDK's re-send off (PRD-251 D8): the Socials
        publisher's calls go through it, since a publish re-sent after a timeout or a
        5xx the platform had already acted on posts twice."""
        if self._composio_once is None and self.api_key:
            with _sdk_init_lock:
                if self._composio_once is None:
                    self._composio_once = _get_composio()(
                        api_key=self.api_key,
                        toolkit_versions={"default": "latest", "shopify": "20260414_00"},
                        max_retries=0,
                    )
        return self._composio_once

    @property
    def toolset(self):
        """Lazy-load Composio with OpenAI Provider."""
        if self._toolset is None and self.api_key:
            with _sdk_init_lock:
                if self._toolset is None:
                    # Use new API: Composio with OpenAIProvider
                    Composio = _get_composio()
                    OpenAIProvider = _get_composio_openai_provider()
                    # Note: Composio SDK sends telemetry to telemetry.composio.dev for usage tracking,
                    # billing, and service monitoring. This is part of their service model.
                    # Initialize Composio client with OpenAI provider
                    self._toolset = Composio(
                        api_key=self.api_key,
                        provider=OpenAIProvider(),
                        # Mirror the pin on `composio` above so the OpenAI-provider
                        # variant doesn't drift back to "latest" for shopify.
                        toolkit_versions={"default": "latest", "shopify": "20260414_00"},
                        # F105: this handle serves only a turn's lookups (searches,
                        # schemas, for_turn action lists), which a turn waits on for
                        # COMPOSIO_LOOKUP_TIMEOUT_SECONDS at most: its calls give up
                        # as soon, un-retried, so a hung call frees its thread. The
                        # SDK's own default is 60 s a try, three tries.
                        timeout=config.COMPOSIO_LOOKUP_TIMEOUT_SECONDS,
                        max_retries=0,
                    )
        return self._toolset
    
    def _resolve_auth_config_id(
        self,
        app_slug: str,
        preferred_auth_config_id: Optional[str] = None,
        preferred_scheme: Optional[str] = None,
    ) -> Optional[str]:
        """
        Find an ENABLED Auth Config ID for an app slug.

        Selection order:
          1. preferred_auth_config_id, if passed (caller knows exactly which one)
          2. ENABLED config matching app_slug AND preferred_scheme (if passed)
          3. ENABLED config matching app_slug (first hit — legacy behaviour)

        PERFORMANCE: Cached for 1 hour. Scheme is part of the cache key so
        OAuth lookups don't poison API_KEY lookups for the same toolkit.
        """
        if preferred_auth_config_id:
            return preferred_auth_config_id

        scheme_norm = (preferred_scheme or "_any").upper()
        cache_key = f"{app_slug.lower()}::{scheme_norm}"
        cached = self._auth_config_cache.get(cache_key)
        if cached is not None:
            value, stored_at = cached
            ttl = self._auth_config_cache_ttl if value else self._auth_config_miss_ttl
            if time.monotonic() - stored_at < ttl:
                return value

        try:
            logger.debug(f"Fetching auth_configs from Composio API for {app_slug} scheme={scheme_norm}")
            # Every page of this toolkit's configs: the project's first page held 20 of
            # 62, and X's own-app config was on page 3 (auth_config_lookup).
            found = newest_enabled(toolkit_auth_configs(self.composio, app_slug), preferred_scheme)
            self._auth_config_cache[cache_key] = (found, time.monotonic())
            return found
        except Exception as e:
            logger.error(f"Error resolving auth config for {app_slug}: {e}")
            return None

    def _remember_auth_config(self, app_slug: str, auth_config_id: str, *schemes: Optional[str]) -> None:
        """A config this process just created is the answer for its toolkit from
        now on — for the scheme it was created with and for "any scheme" — so a
        lookup a moment later never depends on Composio's list having caught up."""
        now = time.monotonic()
        for scheme in ("_any", *[sch for sch in schemes if sch]):
            self._auth_config_cache[f"{app_slug.lower()}::{scheme.upper()}"] = (auth_config_id, now)

    def _get_auth_schemes(self, app_slug: str) -> List[str]:
        """The app's auth schemes: from the synced catalogue, else from Composio's whole
        toolkit list (its first page holds only some of the toolkits)."""
        schemes = catalogued_auth_schemes(app_slug)
        if schemes:
            return schemes
        try:
            slug = app_slug.lower()
            toolkit = next((t for t in self._list_all_toolkits() if (t.slug or "").lower() == slug), None)
            return list(getattr(toolkit, "auth_schemes", None) or [])
        except Exception:
            logger.exception("Failed to read the auth schemes of %s", app_slug)
            return []

    def is_no_auth_app(self, app_slug: str) -> bool:
        """Check if an app requires no authentication (e.g. composio_search)."""
        schemes = self._get_auth_schemes(app_slug)
        return schemes == ["NO_AUTH"] or (len(schemes) == 1 and "NO_AUTH" in schemes)

    def _ensure_auth_config_id(
        self,
        app_slug: str,
        preferred_auth_config_id: Optional[str] = None,
        preferred_scheme: Optional[str] = None,
    ) -> str:
        """
        Get existing Auth Config ID or create a new one with correct scheme.

        If preferred_auth_config_id or preferred_scheme is passed, those are
        threaded through resolution. Creation only happens when nothing exists.

        Raises ValueError for NO_AUTH apps — they don't need auth configs.
        """
        existing_id = self._resolve_auth_config_id(
            app_slug,
            preferred_auth_config_id=preferred_auth_config_id,
            preferred_scheme=preferred_scheme,
        )
        if existing_id:
            return existing_id

        # Check auth schemes
        schemes = self._get_auth_schemes(app_slug)
        logger.info(f"Detected auth schemes for {app_slug}: {schemes}")

        # NO_AUTH apps don't need auth configs — can't create one
        if "NO_AUTH" in schemes:
            raise ValueError(
                f"{app_slug} does not require authentication. "
                f"It can be used directly without a connected account."
            )

        try:
            if "API_KEY" in schemes:
                options = {"type": "use_custom_auth", "authScheme": "API_KEY"}
            elif "BASIC" in schemes:
                options = {"type": "use_custom_auth", "authScheme": "BASIC"}
            else:
                options = {"type": "use_composio_managed_auth"}

            logger.info(f"Creating new Auth Config for {app_slug} with options={options}")
            config = self.composio.auth_configs.create(
                toolkit=app_slug,
                options=options
            )
            self._remember_auth_config(app_slug, config.id, options.get("authScheme"), preferred_scheme)
            return config.id
        except Exception as e:
            if "DefaultAuthConfigNotFound" in str(e) and options.get("type") == "use_composio_managed_auth":
                scheme = custom_auth_fallback_scheme(schemes)  # F251: one the toolkit offers
                logger.warning(f"Managed auth unavailable for {app_slug}, falling back to custom {scheme}")
                try:
                    fallback = {"type": "use_custom_auth", "authScheme": scheme}
                    config = self.composio.auth_configs.create(toolkit=app_slug, options=fallback)
                    self._remember_auth_config(app_slug, config.id, scheme, preferred_scheme)
                    return config.id
                except Exception as e2:
                    logger.error(f"Custom auth fallback also failed for {app_slug}: {e2}")
                    raise ValueError(f"Could not setup authentication for {app_slug}: {str(e2)}")
            logger.error(f"Failed to create auth config for {app_slug}: {e}")
            raise ValueError(f"Could not setup authentication for {app_slug}: {str(e)}")

    def initiate_connection(
        self,
        entity_id: str,
        app: str,
        callback_url: Optional[str] = None,
        auth_config_id: Optional[str] = None,
        auth_scheme: Optional[str] = None,
    ) -> Dict[str, str]:
        """
        Initiate a Composio hosted-auth connection.

        Composio's hosted-auth link handles OAuth, API Key, and Bearer Token
        flows from the same UI — the form Composio renders depends on the
        auth_config's scheme. Pass auth_scheme or auth_config_id to pin which
        scheme this workspace uses (e.g. API_KEY for Shopify merchants where
        managed-install breaks OAuth).

        Args:
            entity_id: Workspace's Composio user_id.
            app: App slug (e.g. "SHOPIFY").
            callback_url: Optional post-auth redirect.
            auth_config_id: Optional explicit auth_config to use (wins over scheme).
            auth_scheme: Optional preferred scheme ("API_KEY" | "OAUTH2" | "BASIC").

        Returns:
            dict with redirect_url + auth_config_id + auth_scheme actually used
            (so callers can persist the choice against the workspace's connection).
        """
        if not self.composio:
            raise ValueError("Composio client not initialized. Set COMPOSIO_API_KEY.")

        try:
            chosen_id = self._ensure_auth_config_id(
                app,
                preferred_auth_config_id=auth_config_id,
                preferred_scheme=auth_scheme,
            )

            connection_request = self.composio.connected_accounts.link(
                user_id=entity_id,
                auth_config_id=chosen_id,
                callback_url=callback_url,
            )

            # Best-effort: look up the chosen config's scheme so callers can
            # persist it. Falls back to whatever the caller asked for.
            resolved_scheme = (auth_scheme or "").upper() or None
            try:
                cfg = self.composio.auth_configs.get(chosen_id)
                resolved_scheme = (
                    getattr(cfg, 'auth_scheme', None)
                    or getattr(cfg, 'authScheme', None)
                    or resolved_scheme
                )
                if resolved_scheme:
                    resolved_scheme = str(resolved_scheme).upper()
            except Exception:
                pass

            return {
                "redirect_url": connection_request.redirect_url,
                "auth_config_id": chosen_id,
                "auth_scheme": resolved_scheme or "",
            }
        except Exception as e:
            logger.error(f"Failed to initiate Composio connection for {app}: {e}")
            raise
    
    @staticmethod
    def _extract_token_from_connection(conn) -> Optional[str]:
        """Extract OAuth token from a connected account object (Pydantic model or dict)."""
        for attr in ('access_token', 'token'):
            val = getattr(conn, attr, None)
            if val and isinstance(val, str):
                return val

        cp = getattr(conn, 'connectionParams', None)
        if cp is None:
            return None
        # Pydantic model (SDK returns AuthConnectionParamsModel)
        token = getattr(cp, 'access_token', None) or getattr(cp, 'token', None)
        if token and isinstance(token, str):
            return token
        # Plain dict fallback
        if isinstance(cp, dict):
            token = cp.get('access_token') or cp.get('token')
            if token:
                return token
        return None

    def get_app_access_token(self, entity_id: str, app: str) -> Optional[str]:
        """
        Retrieve the OAuth access token for a connected app.

        Inspects the connected account object for token attributes.
        Returns None if unavailable (token not exposed or not connected).
        """
        if not self.composio:
            return None

        try:
            # The toolkit's own config first; an account made under an older one is the entity's too.
            connections = toolkit_accounts(self.composio, entity_id, app, self._resolve_auth_config_id(app))

            for conn in connections:
                if conn.status not in ('ACTIVE', 'INITIATED'):
                    continue

                token = self._extract_token_from_connection(conn)
                if token:
                    return token

                # Fetch full details if list response was sparse
                try:
                    detail = self.composio.connected_accounts.get(conn.id)
                    token = self._extract_token_from_connection(detail)
                    if token:
                        return token
                    logger.warning("get_app_access_token: conn %s status=%s connectionParams fields: %s",
                                   conn.id, conn.status, self._connection_params_shape(detail))
                except Exception as detail_err:
                    logger.warning("get_app_access_token: .get(%s) failed: %s", conn.id, detail_err)

            return None
        except Exception as e:
            logger.error(f"Failed to get access token for {app}: {e}")
            return None

    @staticmethod
    def _connection_params_shape(detail: Any) -> Dict[str, str]:
        """What a connected account's connectionParams carry, for the log: each
        field's length, never its value."""
        cp = getattr(detail, 'connectionParams', None)
        shape: Dict[str, str] = {}
        for f in ('access_token', 'token', 'scope', 'token_type', 'base_url', 'refresh_token') if cp else ():
            v = getattr(cp, f, None) if not isinstance(cp, dict) else cp.get(f)
            shape[f] = f"<{len(v)} chars>" if isinstance(v, str) and v else repr(v)
        return shape

    def disconnect_app(self, entity_id: str, app: str) -> int:
        """Remove every connected account the entity holds for ``app`` at Composio, under
        any of the toolkit's configs and in any status (PRD-286 R5), and answer how many
        there were: 0 means Composio holds none. A Composio error is raised, never read
        as "none", so the caller can leave its row as it was."""
        if not self.composio:
            raise ValueError("Composio client not initialized.")
        accounts = every_toolkit_account(self.composio, entity_id, app)
        for account in accounts:
            self.composio.connected_accounts.delete(nanoid=account.id)
        logger.info("Removed %d Composio account(s) for %s", len(accounts), app)
        return len(accounts)

    def disconnect_account(self, entity_id: str, app: str, connected_account_id: str) -> int:
        """Remove one specific Composio connected account owned by ``(entity_id, app)``.

        Verifies tenant/entity ownership via ``every_toolkit_account`` before deletion so an
        account belonging to another workspace can never be deleted, and treats already-deleted
        (missing/404) accounts as a clean no-op (returning ``0``) so local cleanup never deadlocks.
        """
        if not self.composio:
            raise ValueError("Composio client not initialized.")
        cid = (connected_account_id or "").strip()
        if not cid:
            return 0
        owned = every_toolkit_account(self.composio, entity_id, app)
        if not any(getattr(a, "id", None) == cid for a in owned):
            logger.info("Composio account %s not found under entity %s / %s; already removed", cid, entity_id, app)
            return 0
        self.composio.connected_accounts.delete(nanoid=cid)
        logger.info("Removed single Composio account %s for %s", cid, app)
        return 1

    def get_available_apps(self) -> List[Dict[str, Any]]:
        """
        Get all available Composio apps with full pagination.

        The Composio API defaults to 100 items per page. We paginate using
        cursor-based pagination to fetch ALL toolkits (typically 500+).

        Never raises: a failure is logged and gives ``[]``. The catalogue sync
        calls :meth:`fetch_available_apps`, which raises instead.

        Returns:
            List of available apps with metadata
        """
        if not self.composio:
            return []

        try:
            records = self.fetch_available_apps()
            return [{**r, "triggers": r["triggers"] or [], "trigger_count": r["trigger_count"] or 0} for r in records]
        except Exception as e:
            logger.exception(f"Failed to get available apps: {e}")
            return []

    def fetch_available_apps(self) -> List[Dict[str, Any]]:
        """Every Composio app as a catalogue record, raising when the listing fails.

        The catalogue sync's call: an empty list here means Composio listed no apps,
        never that the call failed, so a failure can't pass for an empty catalogue.
        A rejected API key (HTTP 401/403) raises :class:`ComposioAuthError`; any
        other failure propagates as raised. When only the trigger list can't be read,
        an app's ``triggers`` and ``trigger_count`` are ``None``: not known, never "none".
        """
        if not self.composio:
            return []

        try:
            all_apps = self._list_all_toolkits()
        except Exception as exc:
            raise_if_sdk_rejected_key(exc)
            raise
        trigger_map = self._trigger_map_or_none()
        results = [toolkit_app_record(app, trigger_map) for app in all_apps]
        logos_found = sum(1 for r in results if r.get("logo_url"))
        logger.info(f"Composio apps: {len(results)} total, {logos_found} with logos")
        return results

    def _list_all_toolkits(self) -> List[Any]:
        """Every toolkit the SDK lists, following its cursor (max 1000 per page)."""
        # Paginate through all toolkit pages (max 1000 per page)
        all_apps = []
        cursor = None
        page = 0
        while True:
            page += 1
            kwargs = {"limit": 1000}
            if cursor:
                kwargs["cursor"] = cursor
            response = self.composio.toolkits.list(**kwargs)
            items = response.items or []
            all_apps.extend(items)
            total = getattr(response, "total_items", len(all_apps))
            logger.info(
                f"Fetched page {page}: {len(items)} toolkits "
                f"({len(all_apps)}/{int(total)} total)"
            )
            next_cursor = getattr(response, "next_cursor", None)
            if not next_cursor or not items or len(all_apps) >= total:
                break
            cursor = next_cursor

        logger.info(f"Fetched {len(all_apps)} total toolkits from Composio API")
        return all_apps

    def _trigger_map_or_none(self) -> Optional[TriggerMap]:
        """Toolkit slug -> triggers, or ``None`` when Composio's trigger list can't be read
        (some keys may not read it), so the apps are still listed."""
        try:
            trigger_map = triggers_by_toolkit(self.get_trigger_types())
        except (CatalogFetchError, ComposioAuthError):
            logger.exception("Could not read Composio's trigger types")
            return None
        logger.info(f"Built trigger map with {len(trigger_map)} toolkits")
        return trigger_map

    def get_trigger_types(self) -> List[Dict[str, Any]]:
        """Every trigger type Composio lists, raising when the list can't be read to its end."""
        if not self.api_key:
            return []
        # v3.1 defaults toolkit_versions to "latest" — no explicit param needed.
        url = f"{config.COMPOSIO_API_BASE_URL}/triggers_types"
        pages = fetch_pages(url, self.api_key, listing="trigger types", page_size=1000, timeout=15)
        return [item for page in pages for item in page.get("items") or []]

    def get_app_actions(self, app_name: str, *, for_turn: bool = False) -> List[Dict[str, Any]]:
        """
        Get all actions available for an app.

        Args:
            app_name: App name (e.g., "github")
            for_turn: F105 — a turn's lookup (the hint enrichment) asks through the
                lookup handle, whose calls give up after
                COMPOSIO_LOOKUP_TIMEOUT_SECONDS un-retried; the routes and the
                metadata sync keep the SDK's default timeout and retries.

        Returns:
            List of actions with metadata
        """
        sdk = self.toolset if for_turn else self.composio
        if not sdk:
            return []

        try:
            # For listing available actions, use a placeholder user_id
            # The new API requires user_id, but for discovery we can use a temporary one
            # Actions are the same regardless of user - user matters only for execution
            placeholder_user_id = "discovery_placeholder"

            # New API: composio.tools.get(user_id, toolkits=[app_name])
            # Set a high limit to get all actions (default is only 20!)
            tools = sdk.tools.get(
                user_id=placeholder_user_id,
                toolkits=[app_name],
                limit=5000  # Get all actions (many apps exceed 500)
            )
            results = []
            for tool in tools:
                if tool.get("type") != "function":
                    continue
                fn = tool.get("function", {}) or {}
                action_name = fn.get("name") or tool.get("name") or ""
                if not action_name:
                    continue
                results.append(
                    {
                        "name": action_name,
                        "display_name": fn.get("name") or tool.get("display_name") or action_name,
                        "description": fn.get("description") or tool.get("description") or "",
                        "app_name": app_name,
                        "parameters": fn.get("parameters") or tool.get("parameters") or {},
                        # Extract additional metadata if available
                        "response_schema": fn.get("response_schema") or tool.get("response_schema") or {},
                        "tags": tool.get("tags") or fn.get("tags") or [],
                        "category": tool.get("category") or fn.get("category") or None,
                        "is_premium": tool.get("is_premium") or fn.get("is_premium") or False,
                        "metadata": self._sanitize_metadata({
                            k: v
                            for k, v in tool.items()
                            if k
                            not in {
                                "function",
                                "type",
                                "name",
                                "display_name",
                                "description",
                                "parameters",
                                "response_schema",
                                "tags",
                                "category",
                                "is_premium",
                            }
                        }),
                    }
                )
            return results
        except Exception as e:
            logger.error(f"Failed to get actions for {app_name}: {e}")
            return []

    def _sanitize_metadata(self, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """Sanitize metadata to avoid circular references."""
        import json
        sanitized = {}
        for k, v in metadata.items():
            try:
                # Test if value is JSON-serializable (breaks circular refs)
                json.dumps(v, default=str)
                sanitized[k] = v
            except (TypeError, ValueError):
                # Skip non-serializable values (likely circular refs)
                pass
        return sanitized

    def get_all_actions_bulk(self, limit: int = 500, max_pages: int = MAX_PAGES) -> List[Dict[str, Any]]:
        """Fetch all actions/tools in bulk (paged), without per-toolkit calls.

        This is used by the metadata sync to avoid making one Composio API call per app.
        It hits the Composio REST endpoint directly and paginates using `next_cursor`.
        The list is the whole of it or an error: a rejected API key (HTTP 401/403) raises
        ComposioAuthError, any other page that can't be read raises CatalogFetchError.
        """
        if not self.api_key:
            return []

        logger.info(f"Starting bulk actions fetch (limit={limit} per page)...")
        # v3.1 defaults toolkit_versions to "latest" — no explicit param needed.
        url = f"{config.COMPOSIO_API_BASE_URL}/tools"
        out: List[Dict[str, Any]] = []
        for page in fetch_pages(url, self.api_key, listing="actions", page_size=limit, timeout=30, max_pages=max_pages):
            items = page.get("items") or page.get("data") or []
            out.extend(bulk_actions_from_items(items if isinstance(items, list) else []))
            logger.info(f"  Fetched {len(out)} actions so far")
        return out

    # ------------------------------------------------------------------
    # Exact action schema lookup (bypasses broken SDK semantic search)
    # ------------------------------------------------------------------

    def get_action_schemas_by_name(
        self,
        action_names: List[str],
        entity_id: str,
        app_names: List[str],
    ) -> List[Dict[str, Any]]:
        """
        Get OpenAI function-calling schemas for specific Composio actions by name.

        Uses a per-app cache. On first call per app, fetches all action schemas
        from the SDK (one-time cost), then subsequent lookups are instant.

        This bypasses the SDK's semantic search which returns results in
        alphabetical order regardless of query.

        Returns:
            List of dicts with ``action_name`` and ``schema`` keys.
        """
        if not self.toolset:
            logger.warning("[ComposioClient] Toolset not initialized — cannot fetch schemas")
            return []

        import time as _time
        now = _time.monotonic()

        # Ensure each relevant app is cached
        for app in app_names:
            app_upper = app.upper()
            cache_age = now - self._schema_cache_ts.get(app_upper, 0)
            if app_upper not in self._schema_cache or cache_age > self._schema_cache_ttl:
                self._populate_schema_cache(app, entity_id)

        # Look up requested actions — search all cached apps since action names
        # may have multi-word app prefixes (e.g. COMPOSIO_SEARCH_WEB → app COMPOSIO_SEARCH).
        # F105: over a snapshot, since another lookup thread may add an app meanwhile
        # (an app's own cache is replaced whole, never changed in place).
        results = []
        seen = set()
        for name in action_names:
            if name in seen:
                continue
            for app_key, app_cache in list(self._schema_cache.items()):
                if name in app_cache:
                    results.append({
                        "action_name": name,
                        "schema": app_cache[name],
                        "app_name": app_key,
                    })
                    seen.add(name)
                    break

        # If some explicitly-requested actions weren't in the initial cache,
        # re-fetch their app with no limit so all actions are available.
        missing = set(action_names) - seen
        if missing:
            refetched_apps: set = set()
            for name in missing:
                app_key = name.split("_", 1)[0]
                if app_key in refetched_apps:
                    continue
                refetched_apps.add(app_key)
                self._populate_schema_cache(
                    app_key, entity_id,
                    limit=500,
                )
            for name in missing:
                for app_key, app_cache in list(self._schema_cache.items()):
                    if name in app_cache:
                        results.append({
                            "action_name": name,
                            "schema": app_cache[name],
                            "app_name": app_key,
                        })
                        seen.add(name)
                        break

        logger.info(
            "[ComposioClient] get_action_schemas_by_name: requested=%d resolved=%d "
            "actions=%s",
            len(action_names), len(results),
            [r["action_name"] for r in results],
        )
        return results

    def _populate_schema_cache(self, app_name: str, entity_id: str, limit: int = 30):
        """Fetch action schemas for an app and cache them.

        Args:
            app_name: Composio app name (e.g. "GMAIL", "COMPOSIO_SEARCH")
            entity_id: Composio entity/user ID
            limit: Max actions to fetch per app (SDK returns by importance).
                   Initial fetch uses 30 for performance; fallback re-fetch
                   uses 500 to get all actions when explicit names are missing.
        """
        import time as _time
        app_upper = app_name.upper()
        cache: Dict[str, Dict[str, Any]] = {}
        t0 = _time.monotonic()

        try:
            raw_tools = self.toolset.tools.get(
                user_id=entity_id,
                toolkits=[app_name.lower()],
                limit=limit,
            )
            for tool in raw_tools:
                if isinstance(tool, dict):
                    tool_dict = tool
                elif hasattr(tool, "model_dump"):
                    tool_dict = tool.model_dump()
                elif hasattr(tool, "dict"):
                    tool_dict = tool.dict()
                elif hasattr(tool, "__dict__"):
                    tool_dict = dict(tool.__dict__)
                else:
                    continue

                if tool_dict.get("type") != "function":
                    continue
                fn = tool_dict.get("function") or {}
                name = fn.get("name") or ""
                if name:
                    cache[name] = tool_dict

            elapsed = int((_time.monotonic() - t0) * 1000)
            logger.info(
                "[ComposioClient] Cached %d schemas for app=%s in %dms",
                len(cache), app_upper, elapsed,
            )
            # Only update cache on success — preserve existing data on failure
            self._schema_cache[app_upper] = cache
            self._schema_cache_ts[app_upper] = _time.monotonic()
        except Exception as e:
            logger.warning(
                "[ComposioClient] Schema cache failed for app=%s: %s",
                app_upper, e, exc_info=True,
            )

    def search_actions_for_step(
        self,
        search_query: str,
        app_names: List[str],
        entity_id: str,
        limit: int = 5,
        explicit_actions: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Use Composio SDK semantic search to find the best actions for a recipe step.

        Returns OpenAI function-calling tool schemas so each Composio action becomes
        its own top-level tool (the LLM calls ``SLACK_SEND_MESSAGE(channel, text)``
        directly instead of ``composio_execute(action="SLACK_SEND_MESSAGE", ...)``).

        Args:
            search_query: Natural language description of the step's intent
                          (e.g. "send a slack message").
            app_names: Composio toolkit slugs the agent has connected
                       (e.g. ["slack", "gmail"]).
            entity_id: Composio entity / user id (typically workspace_id as str).
            limit: Max actions to return per search (default 5).
            explicit_actions: If provided, fetch these exact action schemas instead
                              of searching.  Power-user override for ``tool_hints.explicit_actions``.

        Returns:
            List of dicts, each with:
                - action_name: e.g. "SLACK_SEND_MESSAGE"
                - schema: OpenAI function-calling tool dict (``{"type":"function","function":{...}}``)
        """
        if not self.toolset:
            logger.warning("Composio toolset not initialized — cannot search actions")
            return []

        # F105: the same search as the same entity within the TTL is answered from
        # memory (core.composio.lookup_cache), as a copy: callers hand the schemas
        # on to a turn's tools.
        kept_key = (
            entity_id, search_query, tuple(n.lower() for n in app_names), limit, tuple(explicit_actions or ()),
        )
        kept = lookup_cache.STEP_SEARCHES.get(kept_key)
        if kept is not None:
            logger.info(
                f"[ComposioClient] search_actions_for_step query={search_query!r} "
                f"apps={app_names} explicit={bool(explicit_actions)} → {len(kept)} actions (kept): "
                f"{[r['action_name'] for r in kept]}"
            )
            return copy.deepcopy(kept)

        results: List[Dict[str, Any]] = []
        seen: set = set()

        try:
            if explicit_actions:
                # Fetch exact action schemas by name
                raw_tools = self.toolset.tools.get(
                    user_id=entity_id,
                    actions=explicit_actions,
                )
                if raw_tools:
                    logger.info(
                        f"[ComposioClient] explicit_actions={explicit_actions} "
                        f"returned {len(raw_tools)} items, types={[type(t).__name__ for t in raw_tools[:3]]}"
                    )
            else:
                # Semantic search scoped to the agent's connected apps
                raw_tools = self.toolset.tools.get(
                    user_id=entity_id,
                    search=search_query,
                    toolkits=[n.lower() for n in app_names],
                    limit=limit,
                )

            for tool in raw_tools:
                # Composio SDK may return dicts or Pydantic/SDK objects.
                # Normalize to dict for consistent downstream handling.
                if isinstance(tool, dict):
                    tool_dict = tool
                elif hasattr(tool, "model_dump"):
                    tool_dict = tool.model_dump()
                elif hasattr(tool, "dict"):
                    tool_dict = tool.dict()
                elif hasattr(tool, "__dict__"):
                    tool_dict = dict(tool.__dict__)
                else:
                    logger.debug(f"Skipping unrecognized tool type: {type(tool)}")
                    continue

                if tool_dict.get("type") != "function":
                    continue
                fn = tool_dict.get("function") or {}
                action_name = fn.get("name") or ""
                if not action_name or action_name in seen:
                    continue
                seen.add(action_name)
                results.append({
                    "action_name": action_name,
                    "schema": tool_dict,  # OpenAI function-calling format
                })

        except Exception as e:
            logger.error(f"Composio semantic search failed (query={search_query!r}): {e}")
        else:
            lookup_cache.STEP_SEARCHES.put(kept_key, copy.deepcopy(results))

        logger.info(
            f"[ComposioClient] search_actions_for_step query={search_query!r} "
            f"apps={app_names} explicit={bool(explicit_actions)} → {len(results)} actions: "
            f"{[r['action_name'] for r in results]}"
        )
        return results

    def execute_action(
        self,
        action: str,
        params: Dict[str, Any],
        entity_id: str,
        connected_account_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Execute a Composio action, pinning ``connected_account_id`` when provided (Issue #2201)."""
        # PRD-251 S0.6 (D16): platform deny list before any network call.
        denial = composio_action_denial(action)
        if denial:
            return denied_result(denial)

        if not self.composio:
            raise ValueError("Composio client not initialized.")

        try:
            # composio>=0.12 rejects manual tools.execute() with version="latest"; skip version check.
            execute_kwargs: Dict[str, Any] = {
                "slug": action,
                "user_id": entity_id,
                "arguments": params,
                "dangerously_skip_version_check": True,
            }
            pinned_account = (connected_account_id or "").strip()
            if pinned_account:
                execute_kwargs["connected_account_id"] = pinned_account
            result = self.composio.tools.execute(**execute_kwargs)

            # Composio API may return errors in the response data without
            # raising an exception.  Detect {"successful": false} responses
            # so callers see a proper failure instead of a false success.
            api_success = True
            api_error = None
            if isinstance(result, dict):
                api_success = result.get("successful", result.get("success", True))
                api_error = result.get("error") or result.get("message")
            elif isinstance(result, list):
                # Batch responses: check first item
                for item in result:
                    if isinstance(item, dict) and item.get("successful") is False:
                        api_success = False
                        api_error = item.get("error") or item.get("message")
                        break

            return {
                "success": bool(api_success),
                "data": result,
                "error": api_error,
            }
        except Exception as e:
            logger.error(f"Failed to execute action {action}: {e}")
            return {
                "success": False,
                "data": None,
                "error": str(e)
            }
    
    def subscribe_to_trigger(
        self, entity_id: str, trigger_name: str, trigger_config: Optional[Dict[str, Any]] = None,
        connected_account_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Create a trigger instance at Composio (the pinned SDK's ``triggers.create``). On
        ``connected_account_id`` when given, alone: with a ``user_id`` the SDK replaces it by
        the user's newest account for the toolkit, in any status. No callback URL: Composio
        sends every trigger's events to the project's one webhook.

        Returns ``{"id", "trigger_name", "status"}``; ``id`` is what ``unsubscribe_trigger`` deletes.
        """
        if not self.composio:
            raise ValueError("Composio client not initialized.")
        owner = {"connected_account_id": connected_account_id} if connected_account_id else {"user_id": entity_id}
        try:
            created = self.composio.triggers.create(trigger_name, trigger_config=trigger_config, **owner)
        except Exception:
            logger.exception("Failed to create trigger %s at Composio", trigger_name)
            raise
        return {"id": created.trigger_id, "trigger_name": trigger_name, "status": "active"}

    def unsubscribe_trigger(self, subscription_id: str) -> bool:
        """
        Remove a trigger instance at Composio by its id (PRD-286 R5): the SDK's
        ``triggers.delete(trigger_id)`` deletes it for good. The SDK has no ``unsubscribe``.

        Returns:
            True if Composio removed it; False when it could not (logged).
        """
        if not self.composio:
            return False

        try:
            self.composio.triggers.delete(trigger_id=subscription_id)
            return True
        except Exception:
            logger.exception("Failed to remove trigger instance %s at Composio", subscription_id)
            return False


# Singleton instance
_client_instance: Optional[ComposioClient] = None


def get_composio_client() -> ComposioClient:
    """Get or create the Composio client singleton (one, even when several
    lookup threads ask at once: F105)."""
    from core.composio.gate import COMPOSIO_DISABLED_MESSAGE, composio_allowed

    if not composio_allowed():
        raise RuntimeError(COMPOSIO_DISABLED_MESSAGE)
    global _client_instance
    if _client_instance is None:
        with _client_lock:
            if _client_instance is None:
                _client_instance = ComposioClient()
    return _client_instance


# =============================================================================
# PRD-233 S2 — availability predicate (the ONE degrade seam)
# =============================================================================
#
# "Available" means the platform can actually reach Composio: a key is
# configured (config only — never os.getenv here) AND the SDK is installed, found
# with find_spec and not imported: importing it loaded the whole SDK at boot, in
# TOOL_SYNC, only to learn it was there; the first real call imports it, through
# _get_composio() (PRD-262 US-032). Every consumer that decides whether to OFFER or
# RUN a Composio tool asks this one predicate; nothing else probes the key.
# Evaluated once per process — ``reset_composio_availability`` resets it for tests.

COMPOSIO_UNAVAILABLE_NO_KEY = "COMPOSIO_KEY is not configured"
# NOTE: keep "composio-openai" out of this string — tool_router's
# _is_fatal_dependency_error() keys on it and would replace the honest
# message with a generic "restart the backend" line.
COMPOSIO_UNAVAILABLE_NO_SDK = "Composio SDK is not installed (composio-core package missing)"
COMPOSIO_SDK_PACKAGE = "composio"  # the SDK's top-level package, which the probe finds

_availability: Optional[Tuple[bool, Optional[str]]] = None


def _probe_composio_availability() -> Tuple[bool, Optional[str]]:
    from core.composio.gate import COMPOSIO_DISABLED_MESSAGE, composio_allowed

    if not composio_allowed():
        return False, COMPOSIO_DISABLED_MESSAGE
    if not config.COMPOSIO_API_KEY:
        return False, COMPOSIO_UNAVAILABLE_NO_KEY
    if find_spec(COMPOSIO_SDK_PACKAGE) is None:
        return False, COMPOSIO_UNAVAILABLE_NO_SDK
    return True, None


def _composio_availability() -> Tuple[bool, Optional[str]]:
    from core.composio.gate import COMPOSIO_DISABLED_MESSAGE, composio_allowed

    if not composio_allowed():
        return False, COMPOSIO_DISABLED_MESSAGE
    global _availability
    if _availability is None:
        _availability = _probe_composio_availability()
    return _availability


def composio_available() -> bool:
    """True when a Composio key is configured AND the SDK is importable."""
    return _composio_availability()[0]


def composio_unavailable_reason() -> Optional[str]:
    """Human-readable reason Composio is unavailable; ``None`` when available."""
    return _composio_availability()[1]


def reset_composio_availability() -> None:
    """Forget the cached probe (tests flip config / SDK presence)."""
    global _availability
    _availability = None
