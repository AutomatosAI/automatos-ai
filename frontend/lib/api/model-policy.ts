/**
 * Install-wide Model Policy API Client (PRD-284 US-302)
 * =====================================================
 *
 * Reads GET /api/models/policy via apiClient to discover whether this install
 * locks LLM/embedding configuration to a single provider and approved model IDs. Since PRD-293 US-216 the
 * answer also says, locked or not, whether a workspace may hold model keys of its own and, for each control
 * the policy can lock, whether it is locked and why, before any save is tried.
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

/** PRD-293 US-216: the controls on Settings → Models the operator's model policy can lock. */
export const MODEL_POLICY_CONTROLS = [
  'provider',
  'model',
  'embeddings',
  'install_keys',
  'workspace_keys',
  'use_own_key',
] as const

export type ModelPolicyControl = (typeof MODEL_POLICY_CONTROLS)[number]

/** Whether a control is locked now and, when it is, why: a sentence naming the operator and the rule. */
export interface ModelPolicyControlLock {
  locked: boolean
  reason: string | null
}

export interface ModelPolicy {
  locked: boolean
  provider: string | null
  allowed_models: string[]
  default_model: string | null
  system_model: string | null
  embedding_model: string | null
  /** PRD-285 §5.9: sent only by a lock on the install's own model server ("Your own model server"). */
  provider_label?: string | null
  /** PRD-285 §5.9: the server's scheme, host and port; null for a caller who may not read it. */
  host?: string | null
  /** PRD-293 US-216: whether a workspace may hold model keys of its own (false: kept to the install). */
  workspace_keys_allowed?: boolean
  /** PRD-293 US-216: each control the policy can lock, locked or not, with the reason. */
  controls?: Readonly<Record<ModelPolicyControl, ModelPolicyControlLock>>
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

/**
 * PRD-285 §5.9: the label and host a lock on the install's own model server sends. A Bedrock lock
 * sends neither, so its parsed policy keeps PRD-284's shape exactly (no extra keys).
 */
function ownServerFields(raw: Record<string, unknown>): Pick<ModelPolicy, 'provider_label' | 'host'> {
  const label = optionalString(raw.provider_label)
  if (!label) return {}
  return { provider_label: label, host: optionalString(raw.host) }
}

function controlLock(value: unknown): ModelPolicyControlLock | null {
  if (!value || typeof value !== 'object') return null
  const fact = value as Record<string, unknown>
  if (typeof fact.locked !== 'boolean') return null
  return { locked: fact.locked, reason: fact.locked ? optionalString(fact.reason) : null }
}

/**
 * PRD-293 US-216: the lock facts, locked or not. Kept only when the answer carries every control, so an
 * answer without them (an older server) parses exactly as before, with no extra keys.
 */
function lockFacts(raw: Record<string, unknown>): Pick<ModelPolicy, 'workspace_keys_allowed' | 'controls'> {
  const sent = raw.controls
  if (typeof raw.workspace_keys_allowed !== 'boolean' || !sent || typeof sent !== 'object') return {}
  const byControl = sent as Record<string, unknown>
  const entries = MODEL_POLICY_CONTROLS.map((control) => [control, controlLock(byControl[control])] as const)
  if (entries.some(([, fact]) => fact === null)) return {}
  const controls = Object.fromEntries(entries) as Record<ModelPolicyControl, ModelPolicyControlLock>
  return { workspace_keys_allowed: raw.workspace_keys_allowed, controls }
}

function parseModelPolicy(raw: Record<string, unknown>): ModelPolicy {
  const facts = lockFacts(raw)
  if (raw.locked !== true) {
    return Object.keys(facts).length > 0 ? { ...UNLOCKED_MODEL_POLICY, ...facts } : UNLOCKED_MODEL_POLICY
  }
  const normalizedProvider = canonicalProvider(optionalString(raw.provider))
  return {
    locked: true,
    provider: normalizedProvider || null,
    allowed_models: stringList(raw.allowed_models),
    default_model: optionalString(raw.default_model),
    system_model: optionalString(raw.system_model),
    embedding_model: optionalString(raw.embedding_model),
    ...ownServerFields(raw),
    ...facts,
  }
}

/**
 * The locked provider as the notice names it: "Your own model server", with " at <host>" when the
 * host is sent (PRD-285 US-303). Null when the lock sends no label (a Bedrock lock) or when unlocked.
 */
export function lockedProviderName(policy: ModelPolicy): string | null {
  if (!policy.locked || !policy.provider_label) return null
  return policy.host ? `${policy.provider_label} at ${policy.host}` : policy.provider_label
}

/** The locked notice's sentence: PRD-284's, followed by the provider's name when the lock sends one. */
export function modelPolicyNoticeText(policy?: ModelPolicy): string {
  const name = policy ? lockedProviderName(policy) : null
  return name ? `${MODEL_POLICY_LOCKED_NOTICE}: ${name}` : MODEL_POLICY_LOCKED_NOTICE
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
