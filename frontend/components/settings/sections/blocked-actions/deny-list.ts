/**
 * PRD-251 S0.6 (D16), on Settings → Blocked actions (PRD-293 US-410) — the install's list of connected-app
 * actions no agent, Playbook or API call may take, as the section reads, edits and saves it, in pure functions.
 *
 * The list is the system setting `composio.denied_actions`: a JSON list of action slugs, read by the server on
 * every call (orchestrator/core/composio/deny_list.py), so a save applies on the next action. The editor holds
 * one slug per line; a save writes the JSON list, trimmed, upper-cased and without repeats.
 *
 * The server refuses every action while the stored value is unreadable and refuses none once the list is empty,
 * so the screen never turns the one into the other by accident: an unreadable value is shown as stored, for
 * repair; a line that is not an action slug stops the save; an empty list is saved only after a second, explicit
 * confirmation. The built-in list is the row's `default_value`, the list the install was seeded with, which a
 * section reset puts back.
 */

export const COMPOSIO_CATEGORY = 'composio'
export const COMPOSIO_DENIED_ACTIONS_KEY = 'denied_actions'

/** A Composio action slug, upper-cased: letters, digits and underscores. */
const ACTION_SLUG_PATTERN = /^[A-Z0-9_]+$/

/** The stored JSON list → slugs, or null when it is not a JSON list of strings. Nothing stored → none. */
export function parseDeniedActions(raw: string | null | undefined): string[] | null {
  if (!raw || !raw.trim()) return []
  try {
    const value: unknown = JSON.parse(raw)
    if (Array.isArray(value) && value.every((slug) => typeof slug === 'string')) return value as string[]
  } catch {
    // Not JSON: the value is unreadable, which the caller shows as stored.
  }
  return null
}

/** One slug per line → the list the server reads: trimmed, upper-cased, without repeats. */
export function normalizeDeniedActions(text: string): string[] {
  const slugs = text
    .split('\n')
    .map((line) => line.trim().toUpperCase())
    .filter((line) => line.length > 0)
  return Array.from(new Set(slugs))
}

/** The normalised lines that are not action slugs (a pasted JSON list, a stored value not yet rewritten). */
export function notActionSlugs(slugs: readonly string[]): string[] {
  return slugs.filter((slug) => !ACTION_SLUG_PATTERN.test(slug))
}

/** The text the editor starts from: the stored slugs one per line, or an unreadable value as stored. */
export function denyListEditorText(raw: string | null | undefined): string {
  const stored = parseDeniedActions(raw)
  return stored === null ? raw ?? '' : stored.join('\n')
}

/** The slugs as the server matches them: upper-cased, trimmed, blank ones left out. */
function matched(slugs: readonly string[]): Set<string> {
  return new Set(slugs.map((slug) => slug.trim().toUpperCase()).filter((slug) => slug.length > 0))
}

/** The built-in slugs (the row's default) that the stored list does not hold. An unreadable list holds none. */
export function builtInMissing(stored: readonly string[] | null, builtIn: readonly string[]): string[] {
  const held = matched(stored ?? [])
  return Array.from(matched(builtIn)).filter((slug) => !held.has(slug))
}

/** The stored slugs that are not built in: the ones the operator added. */
export function addedToBuiltIn(stored: readonly string[] | null, builtIn: readonly string[]): string[] {
  const base = matched(builtIn)
  return Array.from(matched(stored ?? [])).filter((slug) => !base.has(slug))
}
