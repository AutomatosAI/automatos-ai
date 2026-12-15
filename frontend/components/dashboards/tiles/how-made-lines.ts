/**
 * PRD-300 §5.13 (US-216) — the lines of "How this is made", from what the sheet is given: the feed's state (its
 * source, the server's `describe`, its timer and its last run) and the dashboard's record. For each of the three
 * kinds of source: a connected app refreshes on a timer and says its last run; Automatos and a module's records are
 * read as the page opens, with the reader's own access or the module's own record rules. Pure: the clock is given.
 */
import { EVERY } from '@/lib/a2ui/limits'
import { dayWords, everyWords, formatValue, timeAt, type ValueFormat, type WritingOptions } from '@/lib/dashboards/format'
import {
  AUTO,
  AUTOMATOS_SOURCE,
  EACH_OWN_ACCESS,
  MANAGERS_ONLY_LINE,
  READ_AS_YOU_OPEN,
  SHEET_EVERYONE_WHO_CAN_SEE,
  SOMEONE,
  UNCHECKED_PROMISE,
  asModuleAllows,
  changedBy,
  lastRefreshedAt,
  lastRefreshedIn,
  madeBy,
  moduleRecords,
  noModelReads,
  readByModuleRules,
  refreshesSentence,
} from '@/lib/dashboards/labels'
import type { DashboardRecord, FeedState } from '@/lib/dashboards/types'

const MS_PER_SECOND = 1000
const SECONDS_FORMAT: ValueFormat = { style: 'number', digits: 1 }

/** Refreshes: how often, then when the last run was and how long it took; or that it is read as the page opens. */
export function refreshLines(feed: FeedState, now: Date, writing: WritingOptions = {}): readonly string[] {
  const source = feed.source
  if (source.kind === 'automatos') return [READ_AS_YOU_OPEN]
  if (source.kind === 'module') return [readByModuleRules(source.module)]
  if (source.kind === 'unchecked') return []
  const every = refreshesSentence(everyWords(feed.every ?? EVERY.standard))
  if (feed.fetched_at === null) return [every]
  const when = timeAt(feed.fetched_at, now, writing)
  const last = feed.took_ms === null
    ? lastRefreshedAt(when)
    : lastRefreshedIn(when, formatValue(feed.took_ms / MS_PER_SECOND, SECONDS_FORMAT, writing))
  return [every, last]
}

/** Who can see it: the dashboard's audience, then what each person's own access does to a read source. */
export function whoLines(record: DashboardRecord, feed: FeedState | undefined): readonly string[] {
  const audience = record.audience === 'managers' ? MANAGERS_ONLY_LINE : SHEET_EVERYONE_WHO_CAN_SEE
  if (feed?.source.kind === 'automatos') return [audience, EACH_OWN_ACCESS]
  if (feed?.source.kind === 'module') return [audience, asModuleAllows(feed.source.module)]
  return [audience]
}

/** Made by: who made the dashboard (Auto, when Auto drafted it), on which day, from which sentence; who changed it last. */
export function madeLines(record: DashboardRecord, now: Date, writing: WritingOptions = {}): readonly string[] {
  const maker = record.made_by_auto ? AUTO : record.created_by_name ?? SOMEONE
  const made = madeBy(maker, dayWords(record.created_at, now, writing), record.described_as)
  const changed = record.updated_by_name !== null && record.updated_at !== record.created_at
  return changed ? [made, changedBy(record.updated_by_name ?? SOMEONE, dayWords(record.updated_at, now, writing))] : [made]
}

/** The line always present: the figure comes straight from its source and no AI model reads it. */
export function promiseLine(feed: FeedState): string {
  const source = feed.source
  if (source.kind === 'tool') return noModelReads(source.app)
  if (source.kind === 'module') return noModelReads(moduleRecords(source.module))
  if (source.kind === 'datasource') return noModelReads(source.name)
  if (source.kind === 'unchecked') return UNCHECKED_PROMISE
  return noModelReads(AUTOMATOS_SOURCE)
}
