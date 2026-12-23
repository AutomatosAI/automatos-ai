/**
 * Shared types for the BYOK API Keys settings surface (PRD-54).
 *
 * Mirrors the Pydantic response models in `orchestrator/api/user_api_keys.py`
 * so the frontend never guesses a field name (issue #830: the test mutation
 * used to be typed `{ success, message }` while the endpoint's
 * `ApiKeyTestResult` actually returns `valid`).
 */
import type { KeyFollowUpFields } from './models/agents/agent-move-types'

/** Mirrors `ApiKeyValidation` — the live provider-test result on a key save. */
export interface ApiKeyValidation {
  valid: boolean
  message: string
  tested_at: string | null
}

/**
 * Mirrors `ApiKeyOut`. `validation` is populated only on the save response; so are `auto_move` and
 * `agents_to_move` (PRD-287 R16), and only when the key passed.
 */
export interface ApiKeyOut extends KeyFollowUpFields {
  id: number
  provider: string
  display_name: string | null
  masked_key: string
  is_active: boolean
  last_used_at: string | null
  usage_count: number
  created_at: string
  validation: ApiKeyValidation | null
  /**
   * The key's own endpoint (Azure's resource URL) or address (your own model server), sent only to a person
   * who manages keys (PRD-287 §4.5); absent or null otherwise.
   */
  base_url?: string | null
  /**
   * PRD-293 US-210: when a person saved the key, and that person's name. Both null when no person did
   * (a key saved with the install's API key) or for a key saved before this was recorded.
   */
  set_at?: string | null
  set_by_name?: string | null
}

export interface AddKeyPayload {
  provider: string
  api_key: string
  /** Optional: the key card sends none (the route names the key itself). */
  display_name?: string
  /** The key's own endpoint, for providers that take one (Azure, #873). */
  base_url?: string
  /** The workspace an organization-level Anthropic key bills (wrkspc_…). */
  workspace_id?: string
}

/** Mirrors `ApiKeyTestResult` returned by `POST /api/keys/{id}/test`; `auto_move` and `agents_to_move` as on the save. */
export interface ApiKeyTestResult extends KeyFollowUpFields {
  valid: boolean
  message: string
  provider: string
}

export interface PlatformKeyStatus {
  platform_keys: Record<string, { configured: boolean }>
}

export interface ByokPreferences {
  byok_overrides: Record<string, boolean>
}

export interface ProviderOption {
  value: string
  label: string
}
