/**
 * PRD-288 Wave 1 — a module key's scopes in words, from the labels Settings › API keys already has
 * (api-keys/api-key-types.ts), so one scope reads the same on both screens. A scope that list does
 * not know (a scope added after it) is shown as itself, never hidden: the person sees every scope
 * the key will hold before anything happens.
 *
 * Wave 3 (D44) adds the two scopes only a module's own key uses, `records:read` and `records:write`:
 * Settings › API keys does not offer them, because a key that is not a module's reaches no records.
 */
import { COMMON_PERMISSIONS, SERVER_KEY_PERMISSIONS } from '../api-keys/api-key-types'

export interface ScopeView {
  /** The scope as the server names it, and as "Switch on" sends it. */
  readonly scope: string
  readonly label: string
  readonly hint: string | null
}

interface ScopeLabel {
  readonly value: string
  readonly label: string
  readonly hint?: string
}

/** The scopes only a module's own key holds: its own module's records, in its own workspace. */
export const MODULE_KEY_SCOPES: readonly ScopeLabel[] = [
  {
    value: 'records:read',
    label: 'Records: Read',
    hint: "Read this module's own records in this workspace.",
  },
  {
    value: 'records:write',
    label: 'Records: Write',
    hint: "Add, change and remove this module's own records in this workspace, while the module is on.",
  },
]

const KNOWN_SCOPES: ReadonlyMap<string, ScopeLabel> = new Map(
  [...COMMON_PERMISSIONS, ...SERVER_KEY_PERMISSIONS, ...MODULE_KEY_SCOPES].map(
    (option) => [option.value, option] as const,
  ),
)

/** One scope: its label and hint, or the bare scope for one the lists do not know. */
export function scopeView(scope: string): ScopeView {
  const known = KNOWN_SCOPES.get(scope)
  return known ? { scope, label: known.label, hint: known.hint ?? null } : { scope, label: scope, hint: null }
}

/** Every scope, in the order the server sent them. */
export function scopeViews(scopes: readonly string[]): ScopeView[] {
  return scopes.map(scopeView)
}
