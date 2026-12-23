/**
 * Types and option lists for Settings → API keys (components/settings/sections/api-keys/). Mirrors the
 * `/api/api-keys` request and response shapes in orchestrator/api/api_keys.py and services/key_scope_choices.py.
 *
 * `COMMON_PERMISSIONS` stays a list of its own: it is what a public key (the widget, in a web page) may be given,
 * and the scope route answers a server key's scopes. Every scope a server key may be given beyond it comes from
 * `GET /api/api-keys/scopes`.
 */
import type { ModelRoute } from "@/components/models/model-types";

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export type KeyType = "public" | "server";

/**
 * A scope as the server names it ("tasks:read"). The scopes a server key may be given, with their words and what
 * each opens over MCP, are the route's answer (`GET /api/api-keys/scopes`, `KeyScopeChoices` below), never a list
 * kept here.
 */
export type Permission = string;

/** One scope the create form offers: its checkbox label and, where the label needs it, a hint. */
export interface PermissionOption {
  value: Permission;
  label: string;
  group: string;
  /** What the scope lets the key do, in a sentence under the checkbox. */
  hint?: string;
}

export type ExpiryOption = "none" | "30d" | "90d" | "1y";

export interface SdkApiKey {
  id: string;
  name: string;
  key_prefix: string;
  key_type: KeyType;
  permissions: Permission[];
  allowed_domains: string[] | null;
  rate_limit_requests: number | null;
  expires_at: string | null;
  created_at: string;
  last_used_at: string | null;
  is_active: boolean;
  /** PRD-287 US-408: the models a request through a server key may name; null when it names none. */
  model_allow_list?: ModelRoute[] | null;
}

export interface CreateKeyPayload {
  name: string;
  key_type: KeyType;
  permissions: Permission[];
  allowed_domains?: string[];
  rate_limit_requests?: number | null;
  expires_at?: string | null;
  /**
   * PRD-274, PRD-287 US-408: the models a request through a server key may ask a lean agent for, as
   * `{ provider, model_id }`; each must be on the agent's own list too. Sent when the key is made;
   * `GET /api/api-keys` reads it back and `PATCH /api/api-keys/{id}` replaces it afterwards (null clears it).
   */
  model_allow_list?: ModelRoute[];
}

/** One action, or one of the MCP route's own tools, that a scope opens to a key over MCP. */
export interface KeyScopeAction {
  name: string;
  /** The first sentence of what it does. */
  description: string;
  level: "read" | "write" | "destructive";
  /** On a key's call it raises an approval and waits for a person. */
  waits_for_a_person: boolean;
}

/** One scope a server key may be given, as `GET /api/api-keys/scopes` answers it. */
export interface KeyScopeChoice {
  scope: Permission;
  label: string;
  description: string;
  access: "read" | "write";
  actions: KeyScopeAction[];
  tools: KeyScopeAction[];
}

export interface KeyScopeCategory {
  category: string;
  label: string;
  scopes: KeyScopeChoice[];
}

export type KeyScopePresetId = "read_everything" | "read_and_write";

export interface KeyScopePreset {
  id: KeyScopePresetId;
  scopes: Permission[];
}

/** `GET /api/api-keys/scopes`: what the key screen offers a server key, and whether the MCP route is on. */
export interface KeyScopeChoices {
  categories: KeyScopeCategory[];
  presets: KeyScopePreset[];
  mcp: { enabled: boolean; path: string; scope: Permission };
}

export interface CreateKeyResponse {
  id: string;
  name: string;
  key: string;
  key_type: string;
  permissions: string[];
  created_at: string | null;
}

/** The create form's fields as the inputs hold them (rate limit and domains are raw text). */
export interface CreateKeyFormValues {
  formName: string;
  formKeyType: KeyType;
  formPermissions: Set<Permission>;
  formDomains: string;
  formRateLimit: string;
  formExpiry: ExpiryOption;
  /** A server key's allowed models (PRD-287 US-408); a public key sends none. */
  formModelAllowList: ModelRoute[];
}

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/** The scopes either kind of key is offered (a public key only these). "Select All" ticks these and no others. */
export const COMMON_PERMISSIONS: PermissionOption[] = [
  { value: "chat", label: "Chat", group: "Chat" },
  { value: "documents:read", label: "Documents: Read", group: "Documents" },
  { value: "documents:write", label: "Documents: Write", group: "Documents" },
  { value: "data:query", label: "Data: Query", group: "Data" },
  { value: "data:execute", label: "Data: Execute", group: "Data" },
  { value: "agents:read", label: "Agents: Read", group: "Agents" },
  { value: "agents:execute", label: "Agents: Execute", group: "Agents" },
  { value: "missions:read", label: "Missions: Read", group: "Missions" },
  { value: "missions:execute", label: "Missions: Execute", group: "Missions" },
  { value: "playbooks:read", label: "Playbooks: Read", group: "Playbooks" },
  { value: "playbooks:execute", label: "Playbooks: Execute", group: "Playbooks" },
];

export const EXPIRY_OPTIONS: { value: ExpiryOption; label: string }[] = [
  { value: "none", label: "No expiry" },
  { value: "30d", label: "30 days" },
  { value: "90d", label: "90 days" },
  { value: "1y", label: "1 year" },
];
