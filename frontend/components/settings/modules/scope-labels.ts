/**
 * PRD-288 Wave 1 — a module key's scopes in words, from the labels Settings › API keys already has
 * (api-keys/api-key-types.ts), so one scope reads the same on both screens. A scope that list does
 * not know (a scope added after it) is shown as itself, never hidden: the person sees every scope
 * the key will hold before anything happens.
 */
import { COMMON_PERMISSIONS, SERVER_KEY_PERMISSIONS } from '../api-keys/api-key-types'
import type { PermissionOption } from '../api-keys/api-key-types'

export interface ScopeView {
  /** The scope as the server names it, and as "Switch on" sends it. */
  readonly scope: string
  readonly label: string
  readonly hint: string | null
}

const KNOWN_SCOPES: ReadonlyMap<string, PermissionOption> = new Map(
  [...COMMON_PERMISSIONS, ...SERVER_KEY_PERMISSIONS].map((option) => [option.value, option] as const),
)

/** One scope: its API keys label and hint, or the bare scope for one the list does not know. */
export function scopeView(scope: string): ScopeView {
  const known = KNOWN_SCOPES.get(scope)
  return known ? { scope, label: known.label, hint: known.hint ?? null } : { scope, label: scope, hint: null }
}

/** Every scope, in the order the server sent them. */
export function scopeViews(scopes: readonly string[]): ScopeView[] {
  return scopes.map(scopeView)
}
