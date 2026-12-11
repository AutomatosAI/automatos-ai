/**
 * PRD-300 §5.10 (US-217) — the compare route's `changes` in words, under the frame's four groups: Sources (the page's
 * own entry, when what its tiles read changed), Changed, Added and Removed. A part is named by its label or its words
 * and what it is ("“Orders this week”, a figure"); a part that changed says which of its settings did. Pure: it reads
 * the comparison as answered, with the two documents it carries.
 */
import { componentOf, feedsOf, tilesOfFeed } from '@/lib/dashboards/document'
import {
  OTHER_SETTINGS,
  PART_WORDS,
  SETTING_WORDS,
  SOURCES_CHANGED,
  joinWords,
  partChanged,
  partListed,
  partNamed,
  refreshChangedFor,
  sourceChangedFor,
} from '@/lib/dashboards/labels'
import type { DashboardComparison, PageChangeRow, PageComponent, PageMessage } from '@/lib/dashboards/types'
import { isString } from '@/lib/described-pages/guards'

export interface ChangeGroups {
  readonly sources: readonly string[]
  readonly changed: readonly string[]
  readonly added: readonly string[]
  readonly removed: readonly string[]
}

/** The server's name for a change to the page itself (its sources), not to one of its parts. */
const PAGE_ITSELF = '(page)'
const FEEDS_PROP = 'feeds'
const EVERY = 'every'
const NAME_CHARACTERS = 60

function documentsOf(comparison: DashboardComparison): readonly PageMessage[] {
  return [comparison.right.document, comparison.left.document].filter((document): document is PageMessage => document !== null)
}

function wordsOf(component: PageComponent): string | null {
  const words = isString(component.label) ? component.label : isString(component.text) ? component.text : null
  if (words === null || words === '') return null
  const characters = [...words]
  return characters.length <= NAME_CHARACTERS ? words : `${characters.slice(0, NAME_CHARACTERS).join('')}…`
}

function named(id: string, documents: readonly PageMessage[]): string {
  const component = documents.map((document) => componentOf(document, id)).find((found) => found !== undefined)
  if (component === undefined) return id
  const parts: Readonly<Record<string, string>> = PART_WORDS
  const kind = parts[component.component] ?? component.component
  const words = wordsOf(component)
  return words === null ? kind : partNamed(words, kind)
}

function settingsOf(props: readonly string[]): string {
  const words = props.map((prop) => SETTING_WORDS[prop] ?? OTHER_SETTINGS)
  return joinWords(words.filter((word, at) => words.indexOf(word) === at))
}

function withoutEvery(feed: Readonly<Record<string, unknown>>): string {
  const { [EVERY]: _every, ...reads } = feed
  return JSON.stringify(reads)
}

/**
 * One sentence for each source both versions read that differs between them, naming the tiles that read it. A source
 * only one version reads goes with the tiles added or removed, which those groups name.
 */
function sourceSentences(left: PageMessage | null, right: PageMessage | null): readonly string[] {
  if (left === null || right === null) return []
  const before = feedsOf(left)
  const after = feedsOf(right)
  const keys = Object.keys(after).filter((key) => before[key] !== undefined).sort()
  return keys.flatMap((key) => {
    if (JSON.stringify(before[key]) === JSON.stringify(after[key])) return []
    const tiles = tilesOfFeed(right, key).map((tile) => named(tile.id, [right]))
    if (tiles.length === 0) return [SOURCES_CHANGED]
    const refreshOnly = withoutEvery(before[key]) === withoutEvery(after[key])
    return [refreshOnly ? refreshChangedFor(joinWords(tiles)) : sourceChangedFor(joinWords(tiles))]
  })
}

function partSentence(change: PageChangeRow, documents: readonly PageMessage[]): string {
  const name = named(change.component, documents)
  return change.change === 'changed' ? partChanged(name, settingsOf(change.props)) : partListed(name)
}

/** The comparison's changes in words, by group. An empty group is empty: the screen says "Nothing." for it. */
export function changeGroups(comparison: DashboardComparison): ChangeGroups {
  const documents = documentsOf(comparison)
  const page = comparison.changes.find((change) => change.component === PAGE_ITSELF)
  const parts = comparison.changes.filter((change) => change.component !== PAGE_ITSELF)
  const of = (kind: PageChangeRow['change']) =>
    parts.filter((change) => change.change === kind).map((change) => partSentence(change, documents))
  return {
    sources: page !== undefined && page.props.includes(FEEDS_PROP) ? sourceSentences(comparison.left.document, comparison.right.document) : [],
    changed: of('changed'),
    added: of('added'),
    removed: of('removed'),
  }
}
