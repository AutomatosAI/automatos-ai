/**
 * PRD-288 Wave 1 — a module key's scopes in words, from the words Settings › API keys shows, so one
 * scope reads the same on both screens: the scope route's answer (`GET /api/api-keys/scopes`, PRD-299
 * US-204), and while it is not in, the common scopes' labels (api-keys/api-key-types.ts). A scope
 * neither knows (a scope added after them) is shown as itself, never hidden: the person sees every
 * scope the key will hold before anything happens.
 *
 * Wave 3 (D44) adds the two scopes only a module's own key uses, `records:read` and `records:write`:
 * Settings › API keys does not offer them (the scope route leaves them out), because a key that is
 * not a module's reaches no records.
 */
import { COMMON_PERMISSIONS, type KeyScopeChoices } from '../api-keys/api-key-types'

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

/** The scope route's scopes as labels, each with its description as the hint. */
function routeLabels(choices: KeyScopeChoices | undefined): ScopeLabel[] {
  if (!choices) return []
  return choices.categories.flatMap((category) =>
    category.scopes.map((choice) => ({ value: choice.scope, label: choice.label, hint: choice.description })),
  )
}

function knownScopes(choices: KeyScopeChoices | undefined): ReadonlyMap<string, ScopeLabel> {
  const labels: readonly ScopeLabel[] = [...COMMON_PERMISSIONS, ...MODULE_KEY_SCOPES, ...routeLabels(choices)]
  return new Map(labels.map((option) => [option.value, option] as const))
}

function viewOf(scope: string, known: ReadonlyMap<string, ScopeLabel>): ScopeView {
  const label = known.get(scope)
  return label ? { scope, label: label.label, hint: label.hint ?? null } : { scope, label: scope, hint: null }
}

/** One scope: its label and hint (the scope route's words when given), or the bare scope for one none knows. */
export function scopeView(scope: string, choices?: KeyScopeChoices): ScopeView {
  return viewOf(scope, knownScopes(choices))
}

/** Every scope, in the order the server sent them. */
export function scopeViews(scopes: readonly string[], choices?: KeyScopeChoices): ScopeView[] {
  const known = knownScopes(choices)
  return scopes.map((scope) => viewOf(scope, known))
}
