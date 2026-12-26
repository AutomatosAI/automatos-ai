"""
Clerk JWT Verification for FastAPI
PRD-37: SaaS Foundation

Verifies Clerk JWTs using JWKS and extracts user/org claims.

Automatos Go signs in with a token from the ``mobile`` JWT template, not a session
token, so every claim read here must also come from that template or be listed as
left out of it (``core/auth/clerk_mobile_template.py``, PRD-266 US-020).
``tests/test_clerk_azp_check.py`` fails when the two drift apart.
"""

import json
from typing import Optional, Dict, Any
import jwt
from fastapi import HTTPException, status
from jwt import PyJWKClient
import logging
from functools import lru_cache
import httpx

from config import config
from core import editions
from core.auth.clerk_azp import azp_allowed

logger = logging.getLogger(__name__)

# PRD-277 US-103: the ways of signing in whose installs use Clerk at all: they verify a Clerk
# token and call Clerk's API (invitations, user lookup, user deletion). ``saas`` signs people
# in with Clerk; ``local`` signs nobody in and keeps today's behaviour. Any other way of
# signing in (``oidc``, the enterprise edition) never trusts a Clerk token and never calls
# Clerk, even with Clerk's settings left in its environment.
CLERK_SIGN_INS = frozenset({editions.SIGN_IN_CLERK, editions.SIGN_IN_NONE})

CLERK_NOT_USED = "This install does not sign people in with Clerk, so it does not call Clerk."

# How far this server's clock and Clerk's may differ when a token's times are read: a token
# made a moment ago must not be "not yet valid" here, nor one still good at Clerk "expired".
TOKEN_CLOCK_LEEWAY_SECONDS = 5

# Clerk's signing keys could not be fetched, so no token can be checked: the token is not at
# fault, and the caller is told to ask again rather than to sign in again.
SIGN_IN_CHECK_UNAVAILABLE = "Sign-in can't be checked right now. Try again in a moment."
KEYS_RETRY_AFTER_SECONDS = 5


class ClerkNotUsed(ValueError):
    """A call to Clerk's API on an install that does not use Clerk (``CLERK_SIGN_INS``).

    A ``ValueError``, as an unset Clerk secret already is, so every caller that handles
    "Clerk is not set up" handles this too.
    """


def clerk_in_use() -> bool:
    """True where this install signs people in with Clerk, or signs nobody in (``local``)."""
    return editions.current().sign_in in CLERK_SIGN_INS


def _clerk_api_refused(call: str) -> bool:
    """True, with a log line naming the call, where this install must not call Clerk's API."""
    if clerk_in_use():
        return False
    logger.warning("Clerk %s refused: %s", call, CLERK_NOT_USED)
    return True


def _primary_email(user: Dict[str, Any]) -> Optional[str]:
    """A Clerk user object's primary email address, else its first one, else ``None``."""
    email_addresses = user.get("email_addresses", [])
    if not email_addresses:
        return None
    primary = next(
        (e for e in email_addresses if e.get("id") == user.get("primary_email_address_id")),
        email_addresses[0],
    )
    return primary.get("email_address")


def _require_clerk_api(call: str) -> None:
    """Raise ``ClerkNotUsed`` where this install must not call Clerk's API."""
    if _clerk_api_refused(call):
        raise ClerkNotUsed(CLERK_NOT_USED)


class ClerkAuth:
    """
    Clerk JWT verification client.
    
    Verifies tokens issued by Clerk and extracts user/org claims.
    Uses JWKS (JSON Web Key Set) for secure signature verification.
    """
    
    def __init__(self):
        self.clerk_secret_key = config.CLERK_SECRET_KEY
        self.clerk_publishable_key = config.CLERK_PUBLISHABLE_KEY

        # Clerk JWKS URL - format: https://{clerk-frontend-api}/.well-known/jwks.json
        self.jwks_url = config.CLERK_JWKS_URL
        self._jwks_client = None
        
        # Clerk API URL for fetching user details when email not in JWT
        # NOTE: This is a fallback. The proper fix is to configure Clerk Session Token Template
        # to include: {{user.primary_email_address}} in the email claim.
        # All Clerk instances use the same API endpoint
        self.clerk_api_base = "https://api.clerk.com"
        
        if not self.jwks_url:
            logger.warning(
                "CLERK_JWKS_URL not set. Auth will not work. "
                "Set this to your Clerk JWKS URL, e.g., "
                "https://your-app.clerk.accounts.dev/.well-known/jwks.json"
            )
        
        # Cache for email lookups to avoid repeated API calls
        self._email_cache: Dict[str, Optional[str]] = {}
    
    @property
    def jwks_client(self) -> Optional[PyJWKClient]:
        """Lazy-load the JWKS client."""
        if self._jwks_client is None and self.jwks_url:
            self._jwks_client = PyJWKClient(
                self.jwks_url,
                cache_jwk_set=True,
                lifespan=300  # Cache JWKS for 5 minutes
            )
        return self._jwks_client
    
    def verify_token(self, token: str) -> Optional[Dict[str, Any]]:
        """
        Verify a Clerk JWT and return the claims.
        
        Args:
            token: The JWT token from Authorization header
            
        Returns:
            Dict with claims if valid, None if invalid or expired, and None on an
            install that does not sign people in with Clerk (``CLERK_SIGN_INS``)

        Raises:
            HTTPException: 503 with ``Retry-After`` when Clerk's signing keys cannot be
                fetched, so the token can be neither accepted nor refused
        """
        if not clerk_in_use():
            logger.warning("Clerk token refused: this install does not sign people in with Clerk")
            return None
        if not self.jwks_client:
            logger.error("JWKS client not initialized. Cannot verify token.")
            return None
            
        try:
            # Get signing key from JWKS
            signing_key = self.jwks_client.get_signing_key_from_jwt(token)
            
            # PRD-70 FIX-03: Enforce audience validation when CLERK_AUDIENCE is set.
            # This prevents cross-Clerk-app JWT reuse.
            audience = config.CLERK_AUDIENCE or None
            payload = jwt.decode(
                token,
                signing_key.key,
                algorithms=["RS256"],
                audience=audience,
                leeway=TOKEN_CLOCK_LEEWAY_SECONDS,
                options={
                    "verify_aud": bool(audience),
                    "verify_exp": True,
                    "verify_iat": True,
                    "verify_nbf": True,
                }
            )

            # Refuse a token minted for another origin (azp); rules in core/auth/clerk_azp.py.
            if not azp_allowed(payload):
                return None
            return payload
            
        except jwt.ExpiredSignatureError:
            logger.debug("Token expired")
            return None
        except jwt.InvalidTokenError as e:
            logger.debug(f"Invalid token: {e}")
            return None
        except (jwt.PyJWKClientConnectionError, OSError, json.JSONDecodeError) as e:
            # a JSONDecodeError is the key set's (an error page served with a 200): PyJWT answers
            # a token it cannot parse with an InvalidTokenError, above
            logger.error("Clerk's signing keys could not be fetched: %s", e)
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=SIGN_IN_CHECK_UNAVAILABLE,
                headers={"Retry-After": str(KEYS_RETRY_AFTER_SECONDS)},
            ) from e
        except Exception as e:
            logger.error(f"Token verification error: {e}")
            return None
    
    def extract_user_info(self, claims: Dict[str, Any]) -> Dict[str, Any]:
        """
        Extract user information from JWT claims.
        
        Clerk tokens contain user data in various claim keys.
        This method normalizes them into a consistent format.
        
        Args:
            claims: Decoded JWT claims
            
        Returns:
            Normalized user info dict
        """
        # Extract system role from session token customization
        # Session token is configured to include: {"metadata": user.public_metadata}
        # We read from 'metadata' key first (new format), then fall back to 'public_metadata' (legacy)
        metadata = claims.get("metadata", {})
        if isinstance(metadata, dict):
            system_role = metadata.get("role")
        else:
            system_role = None
        
        # Fall back to legacy public_metadata only — never org_role!
        # Clerk org_role ("admin"/"org:admin") is tenant-scoped membership metadata,
        # not a platform-wide super-admin role.
        if not system_role:
            public_metadata = claims.get("public_metadata", {})
            if isinstance(public_metadata, dict):
                raw_role = public_metadata.get("role")
                system_role = raw_role.strip().lower() if isinstance(raw_role, str) and raw_role.strip() else "user"
            else:
                system_role = "user"
        elif not isinstance(system_role, str) or not system_role.strip():
            system_role = "user"
        else:
            system_role = system_role.strip().lower()
        
        # Backwards-compatible alias to avoid NameError in older references
        role = system_role
        
        # Extract email - try multiple claim keys
        # Clerk JWT may have email in different places depending on configuration
        email = (
            claims.get("email") or 
            claims.get("primary_email") or
            claims.get("email_address") or
            claims.get("emailAddress")
        )
        
        # Some Clerk tokens include email_addresses + primary_email_address_id
        if not email:
            email_addresses = claims.get("email_addresses")
            primary_email_id = claims.get("primary_email_address_id")
            if isinstance(email_addresses, list):
                if primary_email_id:
                    for entry in email_addresses:
                        if isinstance(entry, dict) and entry.get("id") == primary_email_id:
                            email = entry.get("email_address")
                            break
                if not email:
                    for entry in email_addresses:
                        if isinstance(entry, dict) and entry.get("email_address"):
                            email = entry.get("email_address")
                            break
        
        # If still no email, try to fetch from Clerk API
        if not email:
            clerk_user_id = claims.get("sub")
            if clerk_user_id:
                # Check cache first
                if clerk_user_id in self._email_cache:
                    email = self._email_cache[clerk_user_id]
                else:
                    # Try to fetch from Clerk API
                    email = self._fetch_email_from_clerk_api(clerk_user_id)
                    self._email_cache[clerk_user_id] = email
        
        # If still no email after API fetch, generate a placeholder
        # This should never happen in production, but prevents crashes
        if not email:
            clerk_user_id = claims.get("sub")
            email = f"{clerk_user_id}@clerk.placeholder"
            # Only log once per user to reduce noise
            if clerk_user_id not in self._email_cache or self._email_cache[clerk_user_id] is None:
                logger.warning(
                    "⚠️  Clerk JWT missing email claim for user %s. Using placeholder: %s\n"
                    "🔧 TO FIX: Configure Clerk Session Token Template to include email:\n"
                    "   1. Go to Clerk Dashboard: https://dashboard.clerk.com\n"
                    "   2. Navigate to: Configure > Sessions > Customize session token\n"
                    "   3. Add this to your token template:\n"
                    '      { "email": "{{user.primary_email_address}}" }\n'
                    "   4. Save and users will need to sign in again for the change to take effect.\n"
                    "   (This is a configuration issue - users DO have emails, they're just not in the JWT)",
                    clerk_user_id,
                    email,
                )
                # Cache the placeholder to avoid repeated warnings
                self._email_cache[clerk_user_id] = email
        
        # Defence-in-depth: Clerk publicMetadata is the source of truth, but a
        # tenant user with stray admin metadata must NEVER be promoted to
        # platform admin. Require the configured platform-staff email domain on
        # top. PRD-175 (F075): the domain is configuration (PLATFORM_STAFF_EMAIL_DOMAIN),
        # not a baked-in literal, so a self-hosted/SaaS operator sets their own.
        staff_domain = (config.PLATFORM_STAFF_EMAIL_DOMAIN or "").strip().lstrip("@").lower()
        email_domain = (
            email.strip().lower().rsplit("@", 1)[1]
            if isinstance(email, str) and "@" in email
            else ""
        )
        is_platform_staff = bool(staff_domain) and email_domain == staff_domain
        if system_role in ("admin", "super_admin") and not is_platform_staff:
            logger.warning(
                "Refusing platform-%s role for %s — Clerk publicMetadata says "
                "%s but email domain is not @%s",
                system_role,
                email,
                system_role,
                staff_domain,
            )
            system_role = "user"
            role = system_role

        first_name = claims.get("first_name")
        last_name = claims.get("last_name")
        combined_name = " ".join(
            part.strip() for part in (first_name, last_name) if isinstance(part, str) and part.strip()
        ) or None
        raw_name = claims.get("name")
        raw_full_name = claims.get("full_name")
        resolved_name = (
            (raw_name.strip() if isinstance(raw_name, str) and raw_name.strip() else None)
            or (raw_full_name.strip() if isinstance(raw_full_name, str) and raw_full_name.strip() else None)
            or combined_name
        )
        return {
            "clerk_user_id": claims.get("sub"),
            "email": email,
            "name": resolved_name,
            "first_name": first_name,
            "last_name": last_name,
            "image_url": claims.get("image_url") or claims.get("profile_image_url"),
            # System role (from session token metadata or legacy public_metadata)
            "role": role,
            "system_role": system_role,  # Explicit key for system-level role
            # Organization claims (if user is in org context)
            "org_id": claims.get("org_id"),
            "org_role": claims.get("org_role"),
            "org_slug": claims.get("org_slug"),
            "org_permissions": claims.get("org_permissions", []),
        }
    
    def _fetch_email_from_clerk_api(self, clerk_user_id: str) -> Optional[str]:
        """
        Fetch user email from Clerk API when not present in JWT.
        
        This is a TEMPORARY WORKAROUND. The proper fix is to configure Clerk's
        Session Token Template to include: {{user.primary_email_address}}
        
        Users always have emails (required for signup), but they're not automatically
        included in JWTs - you must configure the Session Token Template in Clerk Dashboard.
        """
        if _clerk_api_refused("user lookup") or not self.clerk_secret_key:
            return None
        
        try:
            # Use Clerk Backend API to fetch user details
            # API endpoint: GET https://api.clerk.com/v1/users/{user_id}
            api_url = f"{self.clerk_api_base}/v1/users/{clerk_user_id}"
            headers = {
                "Authorization": f"Bearer {self.clerk_secret_key}",
                "Content-Type": "application/json",
            }
            
            # Use httpx with timeout to avoid hanging
            with httpx.Client(timeout=2.0) as client:
                response = client.get(api_url, headers=headers)
                email = _primary_email(response.json()) if response.status_code == 200 else None
                if email:
                    logger.debug(f"✅ Fetched email from Clerk API (workaround) for user {clerk_user_id}: {email}")
                    logger.debug("   ⚠️  Consider configuring Session Token Template to include email in JWT")
                    return email
        except Exception as e:
            # Don't log errors for API fetch failures - it's just a fallback
            logger.debug(f"Failed to fetch email from Clerk API for user {clerk_user_id}: {e}")
        
        return None
    
    def is_configured(self) -> bool:
        """Check if Clerk auth is properly configured."""
        return bool(self.jwks_url and self.clerk_secret_key)

    async def get_org_members(self, org_id: str) -> list[dict]:
        """Fetch members of a Clerk organization."""
        if _clerk_api_refused("organisation member list") or not self.clerk_secret_key:
            return []
        
        api_url = f"{self.clerk_api_base}/v1/organizations/{org_id}/memberships"
        headers = {
            "Authorization": f"Bearer {self.clerk_secret_key}",
            "Content-Type": "application/json",
        }
        
        async with httpx.AsyncClient(timeout=5.0) as client:
            response = await client.get(api_url, headers=headers)
            if response.status_code == 200:
                return response.json().get("data", [])
            logger.error(f"Failed to fetch Clerk org members: {response.text}")
            return []

    async def invite_to_org(self, org_id: str, email: str, role: str, inviter_user_id: str) -> dict:
        """Invite a user to a Clerk organization."""
        _require_clerk_api("organisation invitation")
        if not self.clerk_secret_key:
            raise ValueError("Clerk secret key not configured")

        api_url = f"{self.clerk_api_base}/v1/organizations/{org_id}/invitations"
        headers = {
            "Authorization": f"Bearer {self.clerk_secret_key}",
            "Content-Type": "application/json",
        }
        
        # Clerk roles are org:admin, org:member usually. Map internal roles.
        clerk_role = "org:admin" if role in ["owner", "admin"] else "org:member"
        
        payload = {
            "email_address": email,
            "role": clerk_role,
            "inviter_user_id": inviter_user_id,
            "public_metadata": {"internal_role": role} # Store specific role in metadata
        }
        
        async with httpx.AsyncClient(timeout=5.0) as client:
            response = await client.post(api_url, headers=headers, json=payload)
            if response.status_code == 200:
                return response.json()
            
            error_msg = response.json().get("errors", [{}])[0].get("message", "Unknown error")
            raise ValueError(f"Clerk Invitation Failed: {error_msg}")

    async def create_user_invitation(
        self,
        email: str,
        redirect_url: str,
        public_metadata: Optional[Dict[str, Any]] = None,
        expires_in_days: int = 7,
    ) -> dict:
        """Create a Clerk user invitation (POST /v1/invitations).

        Sends an email via Clerk with a link to sign up. Does NOT require an
        organization. After the invitee signs up, Clerk redirects them to
        ``redirect_url`` and copies ``public_metadata`` onto the new User.

        Returns the Clerk invitation payload (includes ``id`` for revoke).
        Raises ValueError on Clerk API failure, and ``ClerkNotUsed`` where Clerk is not used.
        """
        _require_clerk_api("user invitation")
        if not self.clerk_secret_key:
            raise ValueError("Clerk secret key not configured")

        api_url = f"{self.clerk_api_base}/v1/invitations"
        headers = {
            "Authorization": f"Bearer {self.clerk_secret_key}",
            "Content-Type": "application/json",
        }
        payload: Dict[str, Any] = {
            "email_address": email,
            "redirect_url": redirect_url,
            "notify": True,
            "expires_in_days": expires_in_days,
        }
        if public_metadata:
            payload["public_metadata"] = public_metadata

        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.post(api_url, headers=headers, json=payload)
            if response.status_code == 200:
                return response.json()

            try:
                err = response.json().get("errors", [{}])[0]
                error_msg = err.get("long_message") or err.get("message") or "Unknown error"
            except Exception:
                error_msg = response.text[:300]
            raise ValueError(f"Clerk user invitation failed ({response.status_code}): {error_msg}")

    async def revoke_user_invitation(self, clerk_invitation_id: str) -> bool:
        """Revoke a Clerk user invitation by ID. Idempotent on 404."""
        if _clerk_api_refused("invitation revoke") or not self.clerk_secret_key or not clerk_invitation_id:
            return False
        api_url = f"{self.clerk_api_base}/v1/invitations/{clerk_invitation_id}/revoke"
        headers = {"Authorization": f"Bearer {self.clerk_secret_key}"}
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.post(api_url, headers=headers)
            if response.status_code in (200, 204):
                return True
            if response.status_code == 404:
                logger.info("Clerk invitation already gone: %s", clerk_invitation_id)
                return True
            logger.error("Failed to revoke Clerk invitation %s: %s", clerk_invitation_id, response.text)
            return False

    async def remove_from_org(self, org_id: str, user_id: str) -> None:
        """Remove a user from a Clerk organization."""
        _require_clerk_api("organisation member removal")
        if not self.clerk_secret_key:
            raise ValueError("Clerk secret key not configured")

        api_url = f"{self.clerk_api_base}/v1/organizations/{org_id}/memberships/{user_id}"
        headers = {
            "Authorization": f"Bearer {self.clerk_secret_key}",
            "Content-Type": "application/json",
        }

        async with httpx.AsyncClient(timeout=5.0) as client:
            response = await client.delete(api_url, headers=headers)
            if response.status_code != 200:
                logger.error(f"Failed to remove user from Clerk org: {response.text}")
                # Don't raise error if they are arguably already gone,
                # but good to log.

    async def delete_user(self, clerk_user_id: str) -> bool:
        """Delete a Clerk user by ID.

        Idempotent: returns True if the user was deleted OR was already gone (404).
        Returns False on any other failure (caller decides whether to continue).

        Used by admin workspace purge to fully remove a pilot/demo user.
        """
        _require_clerk_api("user deletion")
        if not self.clerk_secret_key:
            raise ValueError("Clerk secret key not configured")
        if not clerk_user_id:
            return False

        api_url = f"{self.clerk_api_base}/v1/users/{clerk_user_id}"
        headers = {
            "Authorization": f"Bearer {self.clerk_secret_key}",
            "Content-Type": "application/json",
        }

        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.delete(api_url, headers=headers)
            if response.status_code in (200, 204):
                logger.info("Clerk user deleted: %s", clerk_user_id)
                return True
            if response.status_code == 404:
                logger.info("Clerk user already gone: %s", clerk_user_id)
                return True
            logger.error(
                "Failed to delete Clerk user %s: status=%s body=%s",
                clerk_user_id, response.status_code, response.text,
            )
            return False

    def list_users_page(self, limit: int, offset: int) -> list[dict]:
        """One page of this instance's users (GET /v1/users), oldest first.

        Clerk returns a plain JSON array of user objects. Used by the one-time
        production cutover (``scripts/clerk_cutover_relink.py``), which pages with
        ``offset`` until a page comes back shorter than ``limit``. Raises
        ValueError on any failure: an operator step must never act on half a list.
        """
        _require_clerk_api("user list")
        if not self.clerk_secret_key:
            raise ValueError("Clerk secret key not configured")
        api_url = f"{self.clerk_api_base}/v1/users"
        headers = {"Authorization": f"Bearer {self.clerk_secret_key}"}
        params = {"limit": limit, "offset": offset, "order_by": "+created_at"}
        with httpx.Client(timeout=10.0) as client:
            response = client.get(api_url, headers=headers, params=params)
        if response.status_code != 200:
            raise ValueError(f"Clerk user list failed ({response.status_code}) at offset {offset}")
        page = response.json()
        if not isinstance(page, list):
            raise ValueError("Clerk user list: expected a JSON array")
        return page



# Global instance for dependency injection
_clerk_auth: Optional[ClerkAuth] = None


def get_clerk_auth() -> ClerkAuth:
    """Get the global ClerkAuth instance."""
    global _clerk_auth
    if _clerk_auth is None:
        _clerk_auth = ClerkAuth()
    return _clerk_auth
