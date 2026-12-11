/**
 * PRD-300 US-231 — what a `Progress` says: its figure, its target, the share of the target reached in whole per cent,
 * or, when no share can be drawn, the sentence that says why (no figure yet, no target, a target of zero or less).
 * A share over 100 is kept as it is: the bar is drawn full and the words say the real share. Pure.
 */
import { NO_FIGURE_YET, NO_TARGET, TARGET_NOT_ABOVE_ZERO } from '@/lib/dashboards/labels'

const WHOLE = 100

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

function finite(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null
}

/** The figure against its target. Either may still be undefined while bound data has not arrived. */
export function progressOf(value: unknown, of: unknown): ProgressFacts {
  const figure = finite(value)
  const target = finite(of)
  if (figure === null) return { value: null, target, share: null, why: NO_FIGURE_YET }
  if (target === null) return { value: figure, target: null, share: null, why: NO_TARGET }
  if (target <= 0) return { value: figure, target, share: null, why: TARGET_NOT_ABOVE_ZERO }
  return { value: figure, target, share: Math.round((figure / target) * WHOLE), why: null }
}

/** How full the bar is drawn, 0 to 100: a share over 100 fills it, one under 0 leaves it empty. */
export function barFill(share: number): number {
  return Math.min(Math.max(share, 0), WHOLE)
}

export const BAR_MIN = 0
export const BAR_MAX = WHOLE
