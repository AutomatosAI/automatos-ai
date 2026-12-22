/**
 * PRD-300 §5.2 (US-210) — how many columns a `Columns` draws at a dashboard's width. Its children sit side by side
 * at equal widths; on a narrow dashboard they fall: four to two below 848 px, three to one below 632 px, two and
 * four to one below 416 px (the smallest tile is 200 px wide). The width is the dashboard's own, measured, never the
 * window's. Unmeasured (null), it draws every child side by side. Pure.
 *
 * PRD-300 D23 (editing in place) — how many of the grid's 12 columns a part spans at a dashboard's width, by the same
 * three steps, so a row converted to widths (a row of four to quarters, of three to thirds) falls exactly as the row
 * did: below 848 px a quarter takes a half (four side by side become two); below 632 px a third and two-thirds take
 * the whole width (three become one); below 416 px every part does. A half stays a half down to 416 px, as a row of
 * two did. A part without a width is full. Unmeasured, every part takes its own width.
 */
import { FULL_WIDTH, WIDTH_SPANS, type PartWidth } from '@/lib/a2ui/limits'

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

/** The width a part is drawn at on a dashboard `measured` px wide (null: not measured yet). */
export function drawnWidth(width: PartWidth | undefined, measured: number | null): PartWidth {
  const given = width ?? FULL_WIDTH
  if (measured === null) return given
  if (measured < ALL_FALL_TO_ONE) return FULL_WIDTH
  if ((given === 'third' || given === 'two-thirds') && measured < THREE_FALL_TO_ONE) return FULL_WIDTH
  if (given === 'quarter' && measured < FOUR_FALL_TO_TWO) return 'half'
  return given
}

/** How many of the grid's 12 columns a part spans on a dashboard `measured` px wide. */
export function spanFor(width: PartWidth | undefined, measured: number | null): number {
  return WIDTH_SPANS[drawnWidth(width, measured)]
}
