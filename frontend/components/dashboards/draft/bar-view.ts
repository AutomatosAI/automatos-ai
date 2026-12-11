/**
 * PRD-300, the "Tell Auto" bar (A3) — what a dashboard draws from the bar's state: each tile's mark, the legend of
 * the open change, how many changes are kept and not saved, and the messages drawn (the leaving tiles back in place).
 * Pure.
 *
 * - While Auto works: the attached tiles are "Changing"; with none attached the whole surface is (`wholeChanging`).
 * - An open change: its tiles against the document before its sentence (changed, new, leaving).
 * - Kept changes: the document before the open change (or the one held, when none is open) against the shown version.
 *
 * Rows taken apart are never a change: `shown` is given laid out by width (`flattenRows`, as the editor lays it out),
 * and the document it is compared with is laid out the same way here, so a dashboard still in rows (an older one, or a
 * draft Auto made from one) is read as the same parts.
 */
import type { TileMark } from '@/components/dashboards/tiles/tile-context'
import type { PageMessage } from '@/lib/dashboards/types'
import { flattenRows } from '@/lib/dashboards/width-edit'

import type { Exchange } from './exchanges'
import {
  NO_DIFF,
  changingMarks,
  diffSize,
  keptMarks,
  mergeMarks,
  openMarks,
  partDiff,
  withLeaving,
  type PartDiff,
} from './part-diff'

export interface BarState {
  /** The shown version laid out by width (or null: a new dashboard has none). */
  readonly shown: PageMessage | null
  /** The document held for this dashboard, or null. */
  readonly held: PageMessage | null
  readonly open: Exchange | null
  readonly card: Exchange | null
}

export interface BarView {
  readonly marks: ReadonlyMap<string, TileMark>
  readonly legend: readonly TileMark[]
  /** How many tiles the kept changes touch. */
  readonly kept: number
  /** Auto works with no tile attached: the whole surface shimmers. */
  readonly wholeChanging: boolean
  /** The open change's diff, for the leaving tiles. */
  readonly openDiff: PartDiff
}

const LEGEND_ORDER: readonly TileMark[] = ['changed', 'new', 'leaving']

function legendOf(diff: PartDiff): readonly TileMark[] {
  const present: Readonly<Record<string, boolean>> = { changed: diff.changed.size > 0, new: diff.added.size > 0, leaving: diff.leaving.size > 0 }
  return LEGEND_ORDER.filter((mark) => present[mark])
}

export function barView({ shown, held, open, card }: BarState): BarView {
  const working = card !== null && card.fate === 'working'
  const openDiff = open === null ? NO_DIFF : partDiff(open.beforeDocument, held)
  const keptDocument = open === null ? held : open.beforeDocument
  const keptDiff = keptDocument === null ? NO_DIFF : partDiff(shown, flattenRows(keptDocument).message)
  const changing = working && card !== null ? changingMarks(card.tileIds) : new Map<string, TileMark>()
  return {
    marks: mergeMarks(changing, mergeMarks(openMarks(openDiff), keptMarks(keptDiff))),
    legend: legendOf(openDiff),
    kept: diffSize(keptDiff),
    wholeChanging: working && card !== null && card.tileIds.length === 0,
    openDiff,
  }
}

/** The messages to draw: `messages` with the open change's leaving tiles back in place, from the document before it. */
export function drawnMessages(
  messages: readonly PageMessage[],
  open: Exchange | null,
  leaving: ReadonlySet<string>,
  figures: PageMessage | null,
): readonly PageMessage[] {
  const [first, ...rest] = messages
  if (first === undefined || open === null || open.beforeDocument === null || leaving.size === 0) return messages
  return [withLeaving(first, open.beforeDocument, leaving, figures), ...rest]
}
