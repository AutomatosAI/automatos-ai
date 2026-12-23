/**
 * The create form's checks and the `POST /api/api-keys` body built from it. Pure functions,
 * so the create hook only sequences the request.
 */
import {
  COMMON_PERMISSIONS,
  type CreateKeyFormValues,
  type CreateKeyPayload,
  type ExpiryOption,
  type KeyType,
  type Permission,
} from "@/components/settings/api-keys/api-key-types";

const EXPIRY_DAYS: Record<string, number> = {
  "30d": 30,
  "90d": 90,
  "1y": 365,
};

const MS_PER_DAY = 86400000;

/** The scopes a public key may be given: the common ones, the only ones its form shows. */
const PUBLIC_KEY_SCOPES: ReadonlySet<Permission> = new Set(COMMON_PERMISSIONS.map((p) => p.value));

/**
 * The ticked scopes the key will be given. A public key takes only the common scopes: the form
 * hides the server key's own (the scope route's, and mcp:connect) once the type is public, and one
 * ticked before the switch is left behind.
 */
export function grantedPermissions(
  values: Pick<CreateKeyFormValues, "formKeyType" | "formPermissions">,
): Permission[] {
  const ticked = Array.from(values.formPermissions);
  if (values.formKeyType === "server") return ticked;
  return ticked.filter((permission) => PUBLIC_KEY_SCOPES.has(permission));
}

/** Why the form cannot be sent yet (the toast's text), or null when it can. */
export function createFormError(values: CreateKeyFormValues): string | null {
  if (!values.formName.trim()) return "Key name is required";
  if (grantedPermissions(values).length === 0) return "Select at least one permission";
  if (values.formKeyType === "public" && !values.formDomains.trim()) {
    return "Allowed domains are required for public keys";
  }
  return null;
}

/** One domain per non-blank line, for a public key; a server key sends none. */
function allowedDomains(formKeyType: KeyType, formDomains: string): Pick<CreateKeyPayload, "allowed_domains"> {
  if (formKeyType !== "public" || !formDomains.trim()) return {};
  return {
    allowed_domains: formDomains
      .split("\n")
      .map((d) => d.trim())
      .filter(Boolean),
  };
}

/** A positive whole number of requests per minute; anything else sends no limit. */
function rateLimit(formRateLimit: string): Pick<CreateKeyPayload, "rate_limit_requests"> {
  const rateLimitNum = parseInt(formRateLimit, 10);
  if (!isNaN(rateLimitNum) && rateLimitNum > 0) {
    return { rate_limit_requests: rateLimitNum };
  }
  return {};
}

/** The expiry as an ISO timestamp counted from now; "No expiry" sends none. */
function expiresAt(formExpiry: ExpiryOption): Pick<CreateKeyPayload, "expires_at"> {
  if (formExpiry === "none") return {};
  const now = new Date();
  const days = EXPIRY_DAYS[formExpiry] ?? 0;
  if (days <= 0) return {};
  const exp = new Date(now.getTime() + days * MS_PER_DAY);
  return { expires_at: exp.toISOString() };
}

/** A server key's allowed models (PRD-287 US-408), as `{ provider, model_id }`; none chosen, or a public key, sends none. */
function modelAllowList(
  formKeyType: KeyType,
  routes: CreateKeyFormValues["formModelAllowList"],
): Pick<CreateKeyPayload, "model_allow_list"> {
  if (formKeyType !== "server" || routes.length === 0) return {};
  return { model_allow_list: routes.map((route) => ({ provider: route.provider, model_id: route.model_id })) };
}

/** The request body for a new key, from the form as it stands (fields in the API's order). */
export function buildCreatePayload(values: CreateKeyFormValues): CreateKeyPayload {
  return {
    name: values.formName.trim(),
    key_type: values.formKeyType,
    permissions: grantedPermissions(values),
    ...allowedDomains(values.formKeyType, values.formDomains),
    ...rateLimit(values.formRateLimit),
    ...expiresAt(values.formExpiry),
    ...modelAllowList(values.formKeyType, values.formModelAllowList),
  };
}
