/**
 * PRD-300 §5.2 (US-210) — what a `Stat`'s change line says. The direction is said in words ("up", "down") beside its
 * arrow; the size is written by the figure's own format, without its sign. Only `good` decides the tone: the
 * change is `good` (success) when it went the good way, `bad` (destructive) when it went the other, and `plain` (the
 * text colour) when there is no good direction or no movement. A screen reader hears "better" or "worse" exactly
 * when the tone is not plain. Pure.
 */
import type { GoodDirection } from '@/lib/a2ui/limits'
import { formatValue, type ValueFormat } from '@/lib/dashboards/format'
import { BETTER, CHANGE_DOWN, CHANGE_UP, WORSE } from '@/lib/dashboards/labels'

export type ChangeDirection = 'up' | 'down'
export type ChangeTone = 'good' | 'bad' | 'plain'

export interface StatChange {
  /** null when the figure did not move. */
  readonly direction: ChangeDirection | null
  /** "up", "down", or '' when it did not move. */
  readonly words: string
  /** The size of the change, written by the format, with no sign. */
  readonly size: string
  readonly tone: ChangeTone
  /** "better" or "worse" for a screen reader, or null. */
  readonly judgement: string | null
}

function directionOf(change: number): ChangeDirection | null {
  if (change > 0) return 'up'
  if (change < 0) return 'down'
  return null
}

function toneOf(direction: ChangeDirection | null, good: GoodDirection | undefined): ChangeTone {
  if (direction === null || good === undefined || good === 'none') return 'plain'
  return direction === good ? 'good' : 'bad'
}

const JUDGEMENT: Readonly<Record<ChangeTone, string | null>> = { good: BETTER, bad: WORSE, plain: null }

/** The change line of a `Stat`, or null when no change is given (a bound change still empty draws no line). */
export function statChangeOf(change: unknown, good: GoodDirection | undefined, format?: ValueFormat): StatChange | null {
  if (typeof change !== 'number' || !Number.isFinite(change)) return null
  const direction = directionOf(change)
  const tone = toneOf(direction, good)
  return {
    direction,
    words: direction === 'up' ? CHANGE_UP : direction === 'down' ? CHANGE_DOWN : '',
    size: formatValue(Math.abs(change), format),
    tone,
    judgement: JUDGEMENT[tone],
  }
}
