'use client'

/**
 * PRD-292 §4.7–§4.9 — one Command Center number card, as both strips draw it: label, number, a line under it, and a
 * sparkline where there is a trend.
 * - §4.8: a card with a destination is a link to the list behind its number; one with none is not a link.
 * - §4.9: a card that does not follow the page's period says its own window on the line under its number ("now",
 *   "24h", "all time"); where no period is shown, every card says its window.
 * - §4.7: a number whose read failed is a dash in the muted tone (`failedCell`), never 0 and never a healthy colour.
 * - PRD-315 4.9: a card whose read answered that there is nothing to show (`noData`) is left out of the strip. One
 *   that is still being read, or could not be read, stays and says so.
 */
import Link from 'next/link'

import { DEFAULT_PERIOD, periodWindowLabel, type CommandCenterPeriod } from '@/lib/command-center/period'
import { Sparkline, type SparklineTone } from './sparkline'

/** A card's window: the page's period, or one of its own. */
export type CardWindow = { readonly follows: 'period' } | { readonly label: string }

export const FOLLOWS_PERIOD: CardWindow = Object.freeze({ follows: 'period' })
/** A count of what is true at this moment (in flight, waiting, switched on). */
export const NOW: CardWindow = Object.freeze({ label: 'now' })
/** A total since the workspace began. */
export const ALL_TIME: CardWindow = Object.freeze({ label: 'all time' })
/** A health check over the last day. */
export const LAST_DAY: CardWindow = Object.freeze({ label: '24h' })

export interface NumberCell {
  readonly label: string
  readonly value: string
  readonly tone: SparklineTone
  readonly delta: string
  readonly window: CardWindow
  /** The list behind the number; null or absent: no list, not a link. */
  readonly href?: string | null
  readonly spark?: number[]
  /** The read answered, and there is nothing to measure yet: the strip leaves the card out. */
  readonly noData?: boolean
}

/** The page's period, and whether it is shown beside the cards (Summary and Activity draw the select). */
export interface CardFrame {
  readonly period: CommandCenterPeriod
  readonly periodVisible: boolean
}

/** A card drawn with no page around it: no period is shown, so every card names its window. */
export const STANDALONE_FRAME: CardFrame = Object.freeze({ period: DEFAULT_PERIOD, periodVisible: false })

/** A card with no number to show (nothing measured yet, or a failed read). */
export const DASH = '—'
/** The value a failed read shows. */
export const FAILED_VALUE = DASH
/** The line under a failed read's dash. */
export const FAILED_DELTA = 'not available'

/** A read as react-query hands it over: its data, and whether its last fetch failed. */
export interface CardRead<T> {
  readonly data?: T
  readonly isError?: boolean
}

/** The card as a failed read shows it: a muted dash, its destination kept. What was not read is not "no data". */
export function failedCell(cell: NumberCell): NumberCell {
  return { ...cell, value: FAILED_VALUE, tone: 'muted', delta: FAILED_DELTA, spark: undefined, noData: false }
}

/** `cell`, or its failed form when `read` failed. */
export function unlessFailed<T>(read: CardRead<T>, cell: NumberCell): NumberCell {
  return read.isError ? failedCell(cell) : cell
}

/** What the card says about its window, or null when it is the period on screen. */
export function windowCaption(cardWindow: CardWindow, frame: CardFrame): string | null {
  const periodLabel = periodWindowLabel(frame.period)
  const label = 'follows' in cardWindow ? periodLabel : cardWindow.label
  if (!frame.periodVisible) return label
  return label === periodLabel ? null : label
}

/** A link card: the existing cell, with the page's focus ring and a quiet hover. */
const LINK_CARD_CLASS =
  'cell transition-colors hover:bg-muted/40 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring'

const DOT_COLORS: Readonly<Record<SparklineTone, string>> = Object.freeze({
  ok: 'hsl(var(--olive))',
  err: 'hsl(var(--accent))',
  warn: 'hsl(var(--warn-ink))',
  info: 'hsl(var(--info))',
  muted: 'transparent',
})

function Dot({ tone }: { tone: SparklineTone }) {
  if (tone === 'muted') return null
  return (
    <span
      style={{ width: 6, height: 6, borderRadius: '50%', background: DOT_COLORS[tone], display: 'inline-block' }}
    />
  )
}

/** The line under the number: what it means, then its window when that is not the period on screen. */
function CardBody({ cell, frame }: { cell: NumberCell; frame: CardFrame }) {
  const caption = windowCaption(cell.window, frame)
  return (
    <>
      <div className="l">
        <Dot tone={cell.tone} />
        {cell.label}
      </div>
      <div className={`v ${cell.tone === 'muted' ? '' : cell.tone}`}>{cell.value}</div>
      <div style={{ display: 'flex', gap: 8, alignItems: 'flex-end' }}>
        <span className="delta" style={{ flex: 1, minWidth: 0 }}>
          {cell.delta}
          {caption && <span data-testid="card-window">{` · ${caption}`}</span>}
        </span>
        {cell.spark && (
          <div className="spark" style={{ width: 60 }}>
            <Sparkline data={cell.spark} tone={cell.tone === 'muted' ? 'info' : cell.tone} />
          </div>
        )}
      </div>
    </>
  )
}

export function NumberCard({ cell, frame }: { cell: NumberCell; frame: CardFrame }) {
  if (!cell.href) {
    return (
      <div className="cell">
        <CardBody cell={cell} frame={frame} />
      </div>
    )
  }
  return (
    <Link href={cell.href} className={LINK_CARD_CLASS}>
      <CardBody cell={cell} frame={frame} />
    </Link>
  )
}

/** A strip of cards (the `cc-stats` row), without the ones that have no data; nothing when none has. */
export function NumberStrip({ cells, frame }: { cells: readonly NumberCell[]; frame: CardFrame }) {
  const shown = cells.filter((cell) => !cell.noData)
  if (shown.length === 0) return null
  return (
    <div className="cc-stats">
      {shown.map((cell) => (
        <NumberCard key={cell.label} cell={cell} frame={frame} />
      ))}
    </div>
  )
}
