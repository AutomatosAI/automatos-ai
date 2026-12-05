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

/**
 * "Use my key": switching it on can be refused, switching it off never is, so a switch that is on stays free to
 * be switched off whatever the lock says.
 */
export function ownKeyLockOf(policy: ModelPolicy, on: boolean): string | null {
  return on ? null : lockOf(policy, 'use_own_key')
}
