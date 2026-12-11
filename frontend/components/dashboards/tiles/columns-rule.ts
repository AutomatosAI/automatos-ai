/**
 * PRD-300 §5.2 (US-210) — how many columns a `Columns` draws at a dashboard's width. Its children sit side by side
 * at equal widths; on a narrow dashboard they fall: four to two below 848 px, three to one below 632 px, two and
 * four to one below 416 px (the smallest tile is 200 px wide). The width is the dashboard's own, measured, never the
 * window's. Unmeasured (null), it draws every child side by side. Pure.
 */

/** Below this width four columns fall to two. */
export const FOUR_FALL_TO_TWO = 848
/** Below this width three columns fall to one. */
export const THREE_FALL_TO_ONE = 632
/** Below this width two columns, and four, fall to one. */
export const ALL_FALL_TO_ONE = 416

export function columnsFor(children: number, width: number | null): number {
  if (width === null) return children
  if (width < ALL_FALL_TO_ONE) return 1
  if (children === 3 && width < THREE_FALL_TO_ONE) return 1
  if (children === 4 && width < FOUR_FALL_TO_TWO) return 2
  return children
}
