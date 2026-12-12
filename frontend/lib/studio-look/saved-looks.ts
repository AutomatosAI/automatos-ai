/**
 * PRD-301 §4.8, D13 (US-304) — a person's saved looks, as pure functions: a name read from what they typed, a new
 * look's id, and the saved list with one look added, renamed or removed. Each change is stored with
 * PUT /api/themes/studio-look/mine, the person's fields sent back as they are.
 *
 * The limits are the contract's (`SavedStudioLook`): a name of 1 to 40 characters of plain text, an id of 1 to 64
 * of A-Z a-z 0-9 _ -, and at most MAX_SAVED_LOOKS looks (the server's `MAX_SAVED_LOOKS`).
 */
import type { SavedStudioLook, StudioLook } from './contract'

export const MAX_SAVED_LOOKS = 100
export const SAVED_NAME_MAX = 40
export const SAVED_ID_MAX = 64

const CONTROL_CHARACTERS = /[\u0000-\u001f\u007f]/
const RUNS_OF_SPACE = /\s+/g

/** What was typed as a name, its spaces tidied; null when it is empty, too long or not plain text. */
export function savedLookName(typed: string): string | null {
  const name = typed.replace(RUNS_OF_SPACE, ' ').trim()
  if (name.length === 0 || name.length > SAVED_NAME_MAX || CONTROL_CHARACTERS.test(name)) return null
  return name
}

/**
 * The rule a new saved look's id follows, "slug and suffix": the name in lower case with every run of other
 * characters turned into one `-` (ends trimmed, at most SLUG_MAX characters; `look` when nothing is left), then
 * `-` and SUFFIX_LENGTH random characters of a-z 0-9, so two looks of one name never share an id. At most
 * SAVED_ID_MAX characters of A-Z a-z 0-9 _ -.
 */
export const SAVED_ID_RULE = 'slug-and-suffix'
export const SLUG_MAX = 48
export const SUFFIX_LENGTH = 6
const FALLBACK_SLUG = 'look'
const NOT_SLUG = /[^a-z0-9]+/g
const EDGE_DASHES = /^-+|-+$/g
const SUFFIX_ALPHABET = 'abcdefghijklmnopqrstuvwxyz0123456789'

function slugOf(name: string): string {
  const slug = name.toLowerCase().replace(NOT_SLUG, '-').replace(EDGE_DASHES, '').slice(0, SLUG_MAX).replace(EDGE_DASHES, '')
  return slug || FALLBACK_SLUG
}

/** `random` returns a number in [0, 1), as Math.random does; a test passes its own. */
export function savedLookId(name: string, random: () => number = Math.random): string {
  const suffix = Array.from({ length: SUFFIX_LENGTH }, () => SUFFIX_ALPHABET[Math.floor(random() * SUFFIX_ALPHABET.length)]).join('')
  return `${slugOf(name)}-${suffix}`
}

export function isFull(saved: readonly SavedStudioLook[]): boolean {
  return saved.length >= MAX_SAVED_LOOKS
}

/** The list with `look` added under `name` and a new id (one no saved look has). */
export function withSavedLook(
  saved: readonly SavedStudioLook[], name: string, look: StudioLook, random: () => number = Math.random,
): readonly SavedStudioLook[] {
  const taken = new Set(saved.map((each) => each.id))
  let id = savedLookId(name, random)
  while (taken.has(id)) id = savedLookId(name, random)
  return [...saved, { id, name, look }]
}

export function renamedSavedLook(saved: readonly SavedStudioLook[], id: string, name: string): readonly SavedStudioLook[] {
  return saved.map((each) => (each.id === id ? { ...each, name } : each))
}

export function withoutSavedLook(saved: readonly SavedStudioLook[], id: string): readonly SavedStudioLook[] {
  return saved.filter((each) => each.id !== id)
}
