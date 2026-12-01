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

export interface ModelPolicy {
  locked: boolean
  provider: string | null
  allowed_models: string[]
  default_model: string | null
  system_model: string | null
  embedding_model: string | null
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

function parseModelPolicy(raw: unknown): ModelPolicy {
  if (!raw || typeof raw !== 'object') return UNLOCKED_MODEL_POLICY
  const data = raw as Record<string, unknown>
  if (typeof data.locked !== 'boolean' || !data.locked) return UNLOCKED_MODEL_POLICY
  return {
    locked: true,
    provider: optionalString(data.provider),
    allowed_models: stringList(data.allowed_models),
    default_model: optionalString(data.default_model),
    system_model: optionalString(data.system_model),
    embedding_model: optionalString(data.embedding_model),
  }
}

/**
 * Fetch the install-wide model policy. Never throws — resolves to
 * UNLOCKED_MODEL_POLICY if the endpoint is absent or returns an error.
 */
export async function getModelPolicy(): Promise<ModelPolicy> {
  try {
    const getter = (apiClient as { get?: <T = unknown>(path: string) => Promise<T> } | undefined)?.get
    if (typeof getter !== 'function') return UNLOCKED_MODEL_POLICY
    const data = await getter.call(apiClient, MODEL_POLICY_PATH)
    return parseModelPolicy(data)
  } catch {
    return UNLOCKED_MODEL_POLICY
  }
}

/** Whether a (provider, modelId) pair is permitted under `policy`. */
export function isModelAllowedByPolicy(
  policy: ModelPolicy,
  provider: string | null | undefined,
  modelId: string | null | undefined,
): boolean {
  if (!policy.locked) return true
  if (policy.provider && provider && provider !== policy.provider) return false
  if (policy.allowed_models.length > 0 && modelId) {
    return policy.allowed_models.includes(modelId)
  }
  return true
}
