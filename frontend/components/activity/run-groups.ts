/**
 * PRD-315 4.1: repeats in the Activity list are one row. A routine that runs every few minutes filled the list with
 * rows that read the same.
 *
 * The rule: the runs of one routine (an agent's heartbeat, or the workspace's own) or of one Playbook on one day are
 * one group, drawn where the newest of them was. The day is the reader's. Other rows between them do not split a
 * group. A chat, a Mission and a ticket are each their own row, and so is a routine or Playbook that ran once that
 * day.
 *
 * A failure is never hidden in a group that reads as fine: the row says how many failed, and while the group is
 * closed its newest failed runs are drawn under it by themselves (`runsUnder`). Counts are of runs, not of rows, so
 * grouping changes none of them.
 */
import { format, isToday, isYesterday } from 'date-fns'

import type { ActivityFeedItem } from '@/hooks/use-activity-api'

/** The kinds of row that are a run of something that repeats: a heartbeat, a Playbook. */
const REPEATING_TYPES: ReadonlySet<ActivityFeedItem['type']> = new Set(['routine', 'recipe'])
const FAILED = 'failed'
/** How many failed runs a closed group draws under it, the newest first. Opening it shows them all. */
export const FAILED_RUNS_SHOWN = 3

export interface SingleRun {
  readonly kind: 'single'
  readonly key: string
  readonly item: ActivityFeedItem
}

export interface RunGroup {
  readonly kind: 'group'
  readonly key: string
  /** Newest first, as the feed sends them. */
  readonly runs: readonly ActivityFeedItem[]
  readonly latest: ActivityFeedItem
  readonly failed: readonly ActivityFeedItem[]
  /** The list was cut in this day, so it may have more runs than the ones here. */
  readonly partial: boolean
}

export type FeedEntry = SingleRun | RunGroup

/** Whether the list has more rows than these: newer ones on a page before, older ones on a page after. */
export interface ListCut {
  readonly newer: boolean
  readonly older: boolean
}

const NOT_CUT: ListCut = Object.freeze({ newer: false, older: false })

function dayOf(item: ActivityFeedItem): string | null {
  const at = item.started_at ? new Date(item.started_at) : null
  return at && !Number.isNaN(at.getTime()) ? format(at, 'yyyy-MM-dd') : null
}

/** What a run is a run of, on its day; null for a row that does not repeat, or has no time. */
function groupKey(item: ActivityFeedItem): string | null {
  const day = dayOf(item)
  if (!REPEATING_TYPES.has(item.type) || day === null) return null
  return `${item.type}:${item.source_id ?? item.name}:${day}`
}

function runsByKey(items: readonly ActivityFeedItem[]): ReadonlyMap<string, readonly ActivityFeedItem[]> {
  const byKey = new Map<string, ActivityFeedItem[]>()
  for (const item of items) {
    const key = groupKey(item)
    if (key !== null) byKey.set(key, [...(byKey.get(key) ?? []), item])
  }
  return byKey
}

/** The days the list may hold only part of: the one it starts in, the one it ends in. */
function cutDays(items: readonly ActivityFeedItem[], cut: ListCut): ReadonlySet<string | null> {
  const first = cut.newer && items.length > 0 ? [dayOf(items[0])] : []
  const last = cut.older && items.length > 0 ? [dayOf(items[items.length - 1])] : []
  return new Set([...first, ...last])
}

/** The feed's rows with each day's repeats as one group, in the feed's order. */
export function groupRuns(items: readonly ActivityFeedItem[], cut: ListCut = NOT_CUT): readonly FeedEntry[] {
  const byKey = runsByKey(items)
  const partialDays = cutDays(items, cut)
  return items.flatMap((item): FeedEntry[] => {
    const key = groupKey(item)
    const runs = key === null ? [] : byKey.get(key) ?? []
    if (key === null || runs.length < 2) return [{ kind: 'single', key: item.id, item }]
    if (runs[0] !== item) return []
    const failed = runs.filter((run) => run.status === FAILED)
    return [{ kind: 'group', key, runs, latest: item, failed, partial: partialDays.has(dayOf(item)) }]
  })
}

/** The runs drawn under a group's row: all of them once it is open, its newest failed ones while it is closed. */
export function runsUnder(group: RunGroup, open: boolean): readonly ActivityFeedItem[] {
  return open ? group.runs : group.failed.slice(0, FAILED_RUNS_SHOWN)
}

/** A run under its group's row, where every name is the same: its time leads. "12:27 · Morning check". */
export function runTitle(item: ActivityFeedItem): string {
  return item.started_at ? `${format(new Date(item.started_at), 'HH:mm')} · ${item.name}` : item.name
}

function dayWords(at: Date): string {
  if (isToday(at)) return 'today'
  if (isYesterday(at)) return 'yesterday'
  return `on ${format(at, 'EEE d MMM')}`
}

/** "12 runs today, latest 12:27"; "12+" when the list was cut in that day. */
export function runsWords(group: RunGroup): string {
  const count = `${group.runs.length}${group.partial ? '+' : ''} runs`
  const at = group.latest.started_at ? new Date(group.latest.started_at) : null
  return at ? `${count} ${dayWords(at)}, latest ${format(at, 'HH:mm')}` : count
}

/** "2 failed", or null when none did. */
export function failedWords(group: RunGroup): string | null {
  return group.failed.length > 0 ? `${group.failed.length} failed` : null
}
