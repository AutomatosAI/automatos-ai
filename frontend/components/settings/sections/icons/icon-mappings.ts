/**
 * PRD-293 US-410 — the icon list as the Icons section reads, edits and saves it, as pure functions.
 *
 * The list is one stored value, `system_icon_mappings`: a place's key and the icon's name. The section keeps
 * what was read (`saved`) apart from the person's changes (`edits`, only the places whose icon differs from
 * the saved one), so Save sends what was read with only the changed places set, and Discard drops the changes.
 * The route stores the value it is given whole, so the places this screen does not list are sent back as read.
 */
import type { IconGroup } from './copy'

export const ICON_MAPPINGS_KEY = 'system_icon_mappings'
export const ICON_STYLE_KEY = 'active_icon_style'
export const DEFAULT_ICON_STYLE = 'default'

/** An older name of a place, and the place it is now. */
const MOVED_PLACE = { from: 'communication_agent', to: 'communication' } as const

/** An icon's name, or null for none. */
export type IconChoice = string | null
export type IconMappings = Readonly<Record<string, IconChoice>>

function isChoice(value: unknown): value is IconChoice {
  return value === null || typeof value === 'string'
}

/**
 * The stored list, as the section edits it: only names or none, and the older place's icon moved to its new
 * place when that has none (the older key is then not sent back). Anything but an object is an empty list.
 */
export function mappingsOf(value: unknown): IconMappings {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return {}
  const entries = Object.entries(value).filter((entry): entry is [string, IconChoice] => isChoice(entry[1]))
  const kept = Object.fromEntries(entries.filter(([key]) => key !== MOVED_PLACE.from))
  const older = entries.find(([key]) => key === MOVED_PLACE.from)?.[1]
  return older && !kept[MOVED_PLACE.to] ? { ...kept, [MOVED_PLACE.to]: older } : kept
}

/** The stored style, or the default one when it holds no name. */
export function styleOf(value: unknown): string {
  return typeof value === 'string' && value.length > 0 ? value : DEFAULT_ICON_STYLE
}

/** The icon a place shows now: the person's change, else the saved one. */
export function choiceAt(saved: IconMappings, edits: IconMappings, place: string): IconChoice {
  return place in edits ? edits[place] : saved[place] ?? null
}

/** The changes after one choice: a choice that puts the saved icon back is no longer a change. */
export function withChoice(saved: IconMappings, edits: IconMappings, place: string, choice: IconChoice): IconMappings {
  const others = Object.fromEntries(Object.entries(edits).filter(([key]) => key !== place))
  return (saved[place] ?? null) === choice ? others : { ...others, [place]: choice }
}

/** What Save sends: the list as read, with only the changed places set. */
export function mappingsToSave(saved: IconMappings, edits: IconMappings): IconMappings {
  return { ...saved, ...edits }
}

/** The groups holding a change, by id, in the section's order. */
export function changedGroups(groups: readonly IconGroup[], edits: IconMappings): readonly string[] {
  return groups.filter((group) => group.places.some((place) => place.id in edits)).map((group) => group.id)
}

/** How many of the groups' places have an icon in this list. */
export function assignedIn(groups: readonly IconGroup[], list: IconMappings): { readonly assigned: number; readonly of: number } {
  const places = groups.flatMap((group) => group.places)
  return { assigned: places.filter((place) => Boolean(list[place.id])).length, of: places.length }
}
