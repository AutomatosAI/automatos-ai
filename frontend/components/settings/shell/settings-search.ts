/**
 * PRD-293 §4.8, US-307 — "Search settings": what the box searches, and how.
 *
 * The box searches a list of entries, each of a kind. Today every entry is a section (by its name), built from the
 * sections the person has, so a search never finds a section that is not theirs. US-307's settings come from the
 * register's dump as entries of kind `setting`, with no change here.
 *
 * A label matches the whole query anywhere in it, or, failing that, any word of three letters or more of the query
 * ("rate limit" finds Limits). Whole-query matches come first; results keep the list's order within each rank.
 */
import { settingsSectionHref } from '@/lib/settings/sections'
import type { SettingsGroupView, SettingsIconName } from '@/lib/settings/sections'

export type SettingsSearchKind = 'section' | 'setting'

/** The order the kinds are listed in. */
export const SEARCH_KINDS: readonly SettingsSearchKind[] = ['section', 'setting']

export interface SettingsSearchEntry {
  readonly kind: SettingsSearchKind
  /** A section's name, or a setting's label. */
  readonly label: string
  /** Where it lives: a section's group; for a setting, its section and group. */
  readonly where: string
  readonly href: string
  readonly icon: SettingsIconName
}

export interface SettingsSearchHit {
  readonly entry: SettingsSearchEntry
  /** The matched part of the label, as [start, end). */
  readonly match: readonly [number, number]
}

/** The hits by kind, and every hit in the order the box lists them (the keyboard moves through this). */
export interface SettingsSearchResults {
  readonly byKind: Readonly<Record<SettingsSearchKind, readonly SettingsSearchHit[]>>
  readonly ordered: readonly SettingsSearchHit[]
}

const MIN_WORD_LENGTH = 3
const WHOLE_QUERY = 0
const ONE_WORD = 1

/** One entry per section the person has, where it lives being its group. */
export function sectionSearchEntries(groups: readonly SettingsGroupView[]): SettingsSearchEntry[] {
  return groups.flatMap((group) =>
    group.sections.map(({ section }) => ({
      kind: 'section' as const,
      label: section.label,
      where: group.label,
      href: settingsSectionHref(section.id),
      icon: section.icon,
    })),
  )
}

interface Ranked {
  readonly hit: SettingsSearchHit
  readonly rank: number
}

function rankedMatch(entry: SettingsSearchEntry, query: string): Ranked | null {
  const label = entry.label.toLowerCase()
  const whole = label.indexOf(query)
  if (whole !== -1) return { hit: { entry, match: [whole, whole + query.length] }, rank: WHOLE_QUERY }
  const word = query.split(/\s+/).find((part) => part.length >= MIN_WORD_LENGTH && label.includes(part))
  if (word === undefined) return null
  const start = label.indexOf(word)
  return { hit: { entry, match: [start, start + word.length] }, rank: ONE_WORD }
}

const NO_HITS: SettingsSearchResults = { byKind: { section: [], setting: [] }, ordered: [] }

/** The entries matching `query`, by kind; none for a blank query. */
export function searchSettings(entries: readonly SettingsSearchEntry[], query: string): SettingsSearchResults {
  const wanted = query.trim().toLowerCase()
  if (!wanted) return NO_HITS
  const ranked = entries.flatMap((entry) => {
    const found = rankedMatch(entry, wanted)
    return found === null ? [] : [found]
  })
  const sorted = [...ranked].sort((a, b) => a.rank - b.rank).map((found) => found.hit)
  const byKind = {
    section: sorted.filter((hit) => hit.entry.kind === 'section'),
    setting: sorted.filter((hit) => hit.entry.kind === 'setting'),
  }
  return { byKind, ordered: SEARCH_KINDS.flatMap((kind) => byKind[kind]) }
}
