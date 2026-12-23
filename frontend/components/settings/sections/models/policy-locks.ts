/**
 * PRD-293 US-216, §4.10 — why a control on Settings → Models is locked, as the model policy read says it
 * (`GET /api/models/policy`, `controls`: one `{locked, reason}` per control). A locked control is drawn as a
 * locked row with the server's reason; nothing is left out because it is locked.
 *
 * An answer without the facts (a server from before them) still says whether the install is locked: then every
 * control the lock touches carries the lock's own sentence.
 */
import { modelPolicyNoticeText } from '@/lib/api/model-policy'
import type { ModelPolicy, ModelPolicyControl } from '@/lib/api/model-policy'

/** The reason a control is locked now, or null when it is not. */
export function lockOf(policy: ModelPolicy, control: ModelPolicyControl): string | null {
  const fact = policy.controls?.[control]
  if (fact) return fact.locked ? fact.reason ?? modelPolicyNoticeText(policy) : null
  return policy.locked ? modelPolicyNoticeText(policy) : null
}

/** The provider the install's lock keeps calls to; null when it is not locked. */
export function lockedProviderOf(policy: ModelPolicy): string | null {
  return policy.locked ? policy.provider : null
}

/**
 * "Use my key": switching it on can be refused, switching it off never is, so a switch that is on stays free to
 * be switched off whatever the lock says.
 */
export function ownKeyLockOf(policy: ModelPolicy, on: boolean): string | null {
  return on ? null : lockOf(policy, 'use_own_key')
}

/** A row of the install's model settings held by the install's model lock: why, and the value the lock holds. */
export interface RowLock {
  readonly reason: string
  readonly value: string
}

/**
 * The embeddings rows the install's model lock holds, by key, as the old tier card pinned them: the provider to the
 * lock's provider and the model to the lock's embedding model, each where the lock names one. Empty when unlocked.
 */
export function embeddingRowLocks(policy: ModelPolicy): Readonly<Record<string, RowLock>> {
  if (!policy.locked) return {}
  const reason = lockOf(policy, 'embeddings') ?? modelPolicyNoticeText(policy)
  return {
    ...(policy.provider ? { provider: { reason, value: policy.provider } } : {}),
    ...(policy.embedding_model ? { model: { reason, value: policy.embedding_model } } : {}),
  }
}
