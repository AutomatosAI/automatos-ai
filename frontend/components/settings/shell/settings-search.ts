/**
 * PRD-293 §4.8, US-307 — "Search settings": what the box searches, and how.
 *
 * The box searches a list of entries, each of a kind: a section (by its name), and a setting (by its label, from
 * the register, ./settings-register.ts; US-413). Both are built from the sections the person has, so a search
 * never finds a section, or a setting, that is not theirs. A setting's address opens its section with the row in
 * view: the hash names the row (`settingAnchor`), which the section scrolls to (./use-scroll-to-hash.ts).
 *
 * A label matches the whole query anywhere in it, or, failing that, any word of three letters or more of the query
 * ("rate limit" finds Limits). Failing that, a section is found by the other words people look for it by ("theme"
 * finds Appearance; PRD-315 8.2). Whole-query matches come first; results keep the list's order within each rank.
 */
import { settingsSectionHref } from '@/lib/settings/sections'
import type { SettingsGroupView, SettingsIconName, SettingsSection } from '@/lib/settings/sections'

import { searchedSettings, settingAnchor } from './settings-register'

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
  /** Other words the entry is found by, in lower case. */
  readonly words?: readonly string[]
}

export interface SettingsSearchHit {
  readonly entry: SettingsSearchEntry
  /** The matched part of the label, as [start, end); empty when one of the entry's other words matched. */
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
const OTHER_WORD = 2
const NO_PART: readonly [number, number] = [0, 0]

/** One entry per section the person has, where it lives being its group. */
export function sectionSearchEntries(groups: readonly SettingsGroupView[]): SettingsSearchEntry[] {
  return groups.flatMap((group) =>
    group.sections.map(({ section }) => ({
      kind: 'section' as const,
      label: section.label,
      where: group.label,
      href: settingsSectionHref(section.id),
      icon: section.icon,
      words: section.words,
    })),
  )
}

/**
 * One entry per setting of the register with a label and a row, in a section the person has: in the list's order of
 * sections, then the register's. Where it lives is its section and that section's group ("Limits · Workspace").
 * A section everyone has may hold the install's settings (`installSettings`): only the operator, who alone has the
 * Platform group, has rows for those.
 */
export function settingSearchEntries(groups: readonly SettingsGroupView[]): SettingsSearchEntry[] {
  const isOperator = groups.some((group) => group.id === 'platform')
  return groups.flatMap((group) => group.sections
    .filter(({ section }) => isOperator || !section.installSettings)
    .flatMap(({ section }) => settingsOfSection(section, group.label)))
}

function settingsOfSection(section: SettingsSection, groupLabel: string): SettingsSearchEntry[] {
  return searchedSettings()
    .filter((setting) => setting.section === section.id)
    .map((setting) => ({
      kind: 'setting' as const,
      label: setting.label,
      where: `${section.label} · ${groupLabel}`,
      href: settingsSectionHref(section.id, { hash: settingAnchor(setting.category, setting.key) }),
      icon: section.icon,
    }))
}

/** Everything the box searches for the person: their sections, then their settings. */
export function settingsSearchEntries(groups: readonly SettingsGroupView[]): SettingsSearchEntry[] {
  return [...sectionSearchEntries(groups), ...settingSearchEntries(groups)]
}

interface Ranked {
  readonly hit: SettingsSearchHit
  readonly rank: number
}

function rankedMatch(entry: SettingsSearchEntry, query: string): Ranked | null {
  const label = entry.label.toLowerCase()
  const whole = label.indexOf(query)
  if (whole !== -1) return { hit: { entry, match: [whole, whole + query.length] }, rank: WHOLE_QUERY }
  const parts = query.split(/\s+/).filter((part) => part.length >= MIN_WORD_LENGTH)
  const word = parts.find((part) => label.includes(part))
  if (word === undefined) {
    const known = [query, ...parts].some((part) => part.length >= MIN_WORD_LENGTH && entry.words?.some((each) => each.startsWith(part)))
    return known ? { hit: { entry, match: NO_PART }, rank: OTHER_WORD } : null
  }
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
