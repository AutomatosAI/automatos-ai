/**
 * Install-wide Model Policy API Client (PRD-284 US-302)
 * =====================================================
 *
 * Reads GET /api/models/policy via apiClient to discover whether this install
 * locks LLM/embedding configuration to a single provider and approved model IDs.
 *
 * Fails gracefully to UNLOCKED_MODEL_POLICY when the endpoint is unavailable
 * (404 during rolling upgrades, network error, or test stubs without `.get`) so
 * local, hosted, and unlocked enterprise installs remain unaffected.
 */

import { apiClient } from '../api-client'

export const MODEL_POLICY_PATH = '/api/models/policy'

export const MODEL_POLICY_LOCKED_NOTICE =
  "Model provider and allowed models are managed by this install's deployment settings"

export const MODEL_DISALLOWED_NOTICE =
  'Model disallowed by install policy — select an allowed model.'

const PROVIDER_ALIASES: Readonly<Record<string, string>> = {
  aws_bedrock: 'bedrock',
  azure_openai: 'azure',
  'x-ai': 'grok',
  xai: 'grok',
}

/** Normalize a provider slug (trim, lower-case, map legacy aliases to canonical slugs). */
export function canonicalProvider(provider?: string | null): string {
  if (typeof provider !== 'string') return ''
  const cleaned = provider.trim().toLowerCase()
  if (!cleaned) return ''
  return PROVIDER_ALIASES[cleaned] ?? cleaned
}

export interface ModelPolicy {
  locked: boolean
  provider: string | null
  allowed_models: string[]
  default_model: string | null
  system_model: string | null
  embedding_model: string | null
}

export interface ModelPolicyFetchResult {
  policy: ModelPolicy
  ok: boolean
}

export const UNLOCKED_MODEL_POLICY: ModelPolicy = Object.freeze({
  locked: false,
  provider: null,
  allowed_models: [],
  default_model: null,
  system_model: null,
  embedding_model: null,
})

function optionalString(value: unknown): string | null {
  if (typeof value !== 'string') return null
  const trimmed = value.trim()
  return trimmed.length > 0 ? trimmed : null
}

function stringList(value: unknown): string[] {
  if (!Array.isArray(value)) return []
  return value
    .filter((entry): entry is string => typeof entry === 'string')
    .map((entry) => entry.trim())
    .filter((entry) => entry.length > 0)
}

function parseModelPolicy(raw: Record<string, unknown>): ModelPolicy {
  if (raw.locked !== true) return UNLOCKED_MODEL_POLICY
  const normalizedProvider = canonicalProvider(optionalString(raw.provider))
  return {
    locked: true,
    provider: normalizedProvider || null,
    allowed_models: stringList(raw.allowed_models),
    default_model: optionalString(raw.default_model),
    system_model: optionalString(raw.system_model),
    embedding_model: optionalString(raw.embedding_model),
  }
}

/**
 * Fetch the install-wide model policy with transport/status distinction (`ok`).
 * Never throws; returns `{ policy: UNLOCKED_MODEL_POLICY, ok: false }` on
 * transport/auth errors or malformed responses so callers do not cache failures.
 */
export async function fetchModelPolicyResult(): Promise<ModelPolicyFetchResult> {
  try {
    const getter = (apiClient as { get?: <T = unknown>(path: string) => Promise<T> } | undefined)?.get
    if (typeof getter !== 'function') return { policy: UNLOCKED_MODEL_POLICY, ok: false }
    const data = await getter.call(apiClient, MODEL_POLICY_PATH)
    if (!data || typeof data !== 'object' || typeof (data as Record<string, unknown>).locked !== 'boolean') {
      return { policy: UNLOCKED_MODEL_POLICY, ok: false }
    }
    return { policy: parseModelPolicy(data as Record<string, unknown>), ok: true }
  } catch {
    return { policy: UNLOCKED_MODEL_POLICY, ok: false }
  }
}

/**
 * Fetch the install-wide model policy. Never throws — resolves to
 * UNLOCKED_MODEL_POLICY if the endpoint is absent or returns an error.
 */
export async function getModelPolicy(): Promise<ModelPolicy> {
  const { policy } = await fetchModelPolicyResult()
  return policy
}

/** Whether a (provider, modelId) pair is permitted under `policy`. */
export function isModelAllowedByPolicy(
  policy: ModelPolicy,
  provider: string | null | undefined,
  modelId: string | null | undefined,
): boolean {
  if (!policy.locked) return true
  const lockedProvider = canonicalProvider(policy.provider)
  const actualProvider = canonicalProvider(provider)
  if (lockedProvider && actualProvider && actualProvider !== lockedProvider) return false
  if (policy.allowed_models.length > 0 && modelId) {
    return policy.allowed_models.includes(modelId.trim())
  }
  return true
}
