/**
 * PRD-300 US-231 — what a `Progress` says: its figure, its target, the share of the target reached in whole per cent,
 * or, when no share can be drawn, the sentence that says why (no figure yet, no target, a figure or a target that is
 * not a number, a target of zero or less, a share too large to write). A share over 100 is kept as it is: the bar is
 * drawn full and the words say the real share. Bound data may carry a figure as text ("1250.00", as apps often send
 * amounts): a plain number written as text is read as that number, as a `Stat` shows it. Pure.
 */
import {
  FIGURE_NOT_A_NUMBER,
  NO_FIGURE_YET,
  NO_TARGET,
  SHARE_TOO_LARGE,
  TARGET_NOT_ABOVE_ZERO,
  TARGET_SENT_NOT_A_NUMBER,
} from '@/lib/dashboards/labels'

const WHOLE = 100
/** A plain number as a person or an app writes one: digits, a point, a sign. No thousands separator, no unit. */
export const PLAIN_NUMBER = /^-?\d+(\.\d+)?$/

export interface ProgressFacts {
  /** The figure, or null while there is none. */
  readonly value: number | null
  /** The target, or null when there is none. */
  readonly target: number | null
  /** The share of the target reached, in whole per cent; null when no share can be drawn. */
  readonly share: number | null
  /** Why no share is drawn, in a sentence; null when one is. */
  readonly why: string | null
}

/** Nothing there yet (not arrived, or no value in the source). */
const ABSENT = 'absent'
/** A value that is there but is not a number. */
const NOT_A_NUMBER = 'not a number'
type Reading = number | typeof ABSENT | typeof NOT_A_NUMBER

function numberIn(value: unknown): Reading {
  if (value === undefined || value === null) return ABSENT
  const read = typeof value === 'string' && PLAIN_NUMBER.test(value.trim()) ? Number(value.trim()) : value
  return typeof read === 'number' && Number.isFinite(read) ? read : NOT_A_NUMBER
}

function unshared(value: number | null, target: number | null, why: string): ProgressFacts {
  return { value, target, share: null, why }
}

/** The figure against its target. Either may still be undefined while bound data has not arrived. */
export function progressOf(value: unknown, of: unknown): ProgressFacts {
  const figure = numberIn(value)
  const read = numberIn(of)
  const target = typeof read === 'number' ? read : null
  if (figure === ABSENT) return unshared(null, target, NO_FIGURE_YET)
  if (figure === NOT_A_NUMBER) return unshared(null, target, FIGURE_NOT_A_NUMBER)
  if (read === ABSENT) return unshared(figure, null, NO_TARGET)
  if (read === NOT_A_NUMBER) return unshared(figure, null, TARGET_SENT_NOT_A_NUMBER)
  if (read <= 0) return unshared(figure, read, TARGET_NOT_ABOVE_ZERO)
  const share = Math.round((figure / read) * WHOLE)
  if (!Number.isFinite(share)) return unshared(figure, read, SHARE_TOO_LARGE)
  return { value: figure, target: read, share, why: null }
}

/** How full the bar is drawn, 0 to 100: a share over 100 fills it, one under 0 leaves it empty. */
export function barFill(share: number): number {
  return Math.min(Math.max(share, 0), WHOLE)
}

export const BAR_MIN = 0
export const BAR_MAX = WHOLE
